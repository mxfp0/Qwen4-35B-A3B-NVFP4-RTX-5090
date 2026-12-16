"""Build the document-disjoint text calibration corpus for the Swift hybrid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import random
from urllib.request import urlopen
import xml.etree.ElementTree as ET


WIDTH = 2048
SHARES = {"train": 8, "selection": 1, "check": 1}
GO_REV = "194de8fbfaf4c3ed54e1a3c1b14fc67a830b8d95"
GIT_REV = "fbe8d3079d4a96aeb4e4529cc93cc0043b759a05"
MATH_REV = "a1d4e43b56e53f7022f9eb04f727ee3b7d2c3ea3"
SCIENCE_REV = "78b742a7fed1379705c5d882cee1ebfab7f58dc9"
OASST_REV = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
HERMES_REV = "dae3e1d28cfbcf4b915c04ea1e072030529b4bda"


@dataclass(frozen=True)
class Document:
    source: str
    text: str


def digest(data):
    return hashlib.sha256(data).hexdigest()


def raw(repo, revision, path):
    return f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"


def gutenberg(book):
    return f"https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt"


def modules(repo, revision, numbers):
    return [raw(f"openstax/{repo}", revision, f"modules/m{num}/index.cnxml")
            for num in numbers]


def prose(data):
    lines = data.decode("utf-8-sig").splitlines()
    start = next(i + 1 for i, line in enumerate(lines) if line.startswith("*** START OF"))
    end = next(i for i, line in enumerate(lines) if line.startswith("*** END OF"))
    return "\n".join(lines[start:end]).strip()


def textbook(data):
    root = ET.fromstring(data)
    content = root.find("{*}content")
    if content is None:
        raise ValueError("Textbook module is missing content")
    return "\n".join(" ".join(" ".join(section.itertext()).split()) for section in content)


def chat(turns):
    return "".join(f"<|im_start|>{role}\n{content}<|im_end|>\n" for role, content in turns)


def dialogue(source, data):
    for line in gzip.decompress(data).splitlines():
        tree = json.loads(line)
        turns = []
        message = tree["prompt"]
        if message["lang"] not in {"en", "es", "de", "fr", "ru", "zh"}:
            continue
        while message and not message["deleted"] and not message["synthetic"]:
            role = "user" if message["role"] == "prompter" else "assistant"
            turns.append((role, message["text"]))
            children = message["replies"]
            message = min(children, key=lambda row: row["message_id"]) if children else None
        if len(turns) >= 2:
            yield Document(f"{source}#{tree['message_tree_id']}", chat(turns))


def tooling(source, data):
    roles = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}
    for record in json.loads(data):
        turns = [(roles[turn["from"]], turn["value"]) for turn in record["conversations"]]
        yield Document(f"{source}#{record['id']}", chat(turns))


def fetch(url, cache):
    path = cache / digest(url.encode())
    if path.exists():
        return path.read_bytes()
    with urlopen(url, timeout=20) as response:
        data = response.read()
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return data


def corpus(cache):
    sources = {
        "english_prose": ([gutenberg(book) for book in
                           (1342, 84, 11, 345, 98, 2701, 76, 1952, 1400, 1661, 1260, 219)],
                          prose),
        "multilingual_prose": ([gutenberg(book) for book in
                                (17489, 17989, 17984, 17980, 799, 1619, 2000,
                                 320, 17013, 14155, 22367, 2229, 6647, 7205)], prose),
        "code": ([raw("golang/go", GO_REV, f"src/{name}.go") for name in
                  ("archive/tar/reader", "image/png/reader", "encoding/json/decode",
                   "bufio/bufio", "bytes/bytes", "compress/flate/inflate", "net/http/request",
                   "os/file", "time/time", "unicode/utf8/utf8", "flag/flag",
                   "fmt/scan", "strconv/atof")], bytes.decode),
        "technical_docs": ([raw("git/git", GIT_REV, f"Documentation/git-{name}.txt") for name in
                            ("rebase", "merge", "diff", "log", "commit", "push", "clone",
                             "fetch", "checkout", "status", "config", "reset")], bytes.decode),
        "mathematics": (modules("osbooks-calculus-bundle", MATH_REV,
                                (53477, 53478, 53479, 53480, 53481, 53485, 53489,
                                 53491, 53492, 53493, 53495, 53573, 53575, 53576)), textbook),
        "chemistry": (modules("osbooks-chemistry-bundle", SCIENCE_REV,
                               (68667, 68674, 68683, 68690, 68692, 68696, 68698,
                                68700, 68702, 68703, 68709, 68710, 68713, 68714,
                                68716, 68724)), textbook),
    }
    oasst = (f"https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/{OASST_REV}"
             "/2023-04-12_oasst_ready.trees.jsonl.gz")
    hermes = (f"https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1"
              f"/resolve/{HERMES_REV}/func-calling.json")
    urls = [url for group, _ in sources.values() for url in group] + [oasst, hermes]
    with ThreadPoolExecutor(max_workers=12) as executor:
        data = dict(zip(urls, executor.map(lambda url: fetch(url, cache), urls), strict=True))
    groups = {name: [Document(url, parse(data[url])) for url in urls]
              for name, (urls, parse) in sources.items()}
    groups["dialogue"] = list(dialogue(oasst, data[oasst]))
    groups["tool_use"] = list(tooling(hermes, data[hermes]))
    return groups, {url: digest(content) for url, content in data.items()}


def pack(documents, tokenizer, rng, width=WIDTH):
    """Use a source document at most once and keep records whole where possible."""
    records = iter(sorted(documents, key=lambda _: rng.random()))
    used = set()
    for split, count in SHARES.items():
        for _ in range(count):
            tokens, sources = [], []
            while len(tokens) < width:
                doc = next(records, None)
                if doc is None:
                    raise ValueError(f"Too few distinct source documents for {split}")
                fingerprint = digest(doc.text.encode())
                if fingerprint in used or not doc.text:
                    continue
                used.add(fingerprint)
                remaining = width - len(tokens)
                new = tokenizer.encode(doc.text, add_special_tokens=False).ids
                tokens.extend(new[:remaining])
                sources.append({"source": doc.source, "text_sha256": fingerprint,
                                "tokens": min(remaining, len(new))})
                if len(tokens) < width:
                    tokens.append(tokenizer.token_to_id("<|im_end|>"))
            yield split, tokens, sources


def write_json(path, value):
    data = (json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            + "\n").encode()
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return digest(data)


def build(tokenizer_path, cache, out):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.token_to_id("<|im_end|>") is None:
        raise ValueError("Expected the Qwen chat tokenizer")
    groups, hashes = corpus(cache)
    rng = random.Random(20261216)
    records = {split: [] for split in SHARES}
    source_splits = {}
    text_splits = {}
    for domain, documents in groups.items():
        for split, tokens, sources in pack(documents, tokenizer, rng):
            for source in sources:
                for key, splits in (("source", source_splits), ("text_sha256", text_splits)):
                    if splits.setdefault(source[key], split) != split:
                        raise ValueError(f"{domain} source document occurs in multiple splits")
            records[split].append((domain, tokens, sources))
    manifest = {"width": WIDTH, "seed": 20261216, "source_sha256": hashes,
                "tokenizer_sha256": digest(tokenizer_path.read_bytes()), "splits": {}}
    for split, rows in records.items():
        rng.shuffle(rows)
        tokens_sha256 = write_json(out / f"{split}.json", [tokens for _, tokens, _ in rows])
        manifest["splits"][split] = {
            "tokens_sha256": tokens_sha256,
            "sequences": [{"domain": domain, "documents": sources} for domain, _, sources in rows],
        }
    write_json(out / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    build(args.tokenizer, args.cache, args.out)


if __name__ == "__main__":
    main()
