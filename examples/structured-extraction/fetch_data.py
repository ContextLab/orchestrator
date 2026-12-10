"""Download the demo's documents and their ground truth from arXiv.

For each of ten arXiv categories, takes the first two papers submitted in the first week of March
2025 (arXiv API query, sorted by submission date). For each paper it saves:

- inputs/papers/<id>.txt: the plain text of the paper's abstract page (https://arxiv.org/abs/<id>),
  navigation and all, which is what the pipeline extracts from;
- an entry in inputs/ground_truth.json taken from the arXiv API's Atom feed (a separate source):
  title, authors, year of first submission and primary category.

Run from anywhere:  .venv/bin/python examples/structured-extraction/fetch_data.py
"""

import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

HERE = Path(__file__).parent
CATEGORIES = ["cs.CL", "cs.CV", "astro-ph.GA", "cond-mat.mtrl-sci", "math.AP", "q-bio.NC",
              "econ.EM", "stat.ME", "quant-ph", "hep-th"]
PER_CATEGORY = 2
WINDOW = "[202503010000 TO 202503072359]"
API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
HEADERS = {"User-Agent": "orchestrator-example/0.1 (structured-extraction demo)"}


def query(client: httpx.Client, category: str) -> list[dict]:
    params = {"search_query": f"cat:{category} AND submittedDate:{WINDOW}",
              "sortBy": "submittedDate", "sortOrder": "ascending",
              "max_results": PER_CATEGORY}
    resp = client.get(API, params=params)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    papers = []
    for entry in root.findall("a:entry", NS):
        arxiv_id = entry.find("a:id", NS).text.rsplit("/abs/", 1)[1]
        papers.append({
            "id": re.sub(r"v\d+$", "", arxiv_id),
            "title": " ".join(entry.find("a:title", NS).text.split()),
            "authors": [a.find("a:name", NS).text.strip() for a in entry.findall("a:author", NS)],
            "year": int(entry.find("a:published", NS).text[:4]),
            "primary_category": entry.find("arxiv:primary_category", NS).attrib["term"],
            "queried_category": category,
        })
    return papers


def page_text(client: httpx.Client, arxiv_id: str) -> str:
    resp = client.get(f"https://arxiv.org/abs/{arxiv_id}")
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    lines = (line.strip() for line in soup.get_text("\n").splitlines())
    return "\n".join(line for line in lines if line) + "\n"


def main() -> None:
    papers_dir = HERE / "inputs" / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)
    truth: dict[str, dict] = {}
    with httpx.Client(headers=HEADERS, timeout=60, follow_redirects=True) as client:
        for category in CATEGORIES:
            for paper in query(client, category):
                if paper["id"] in truth:
                    continue
                time.sleep(3)  # arXiv asks for at most one request every three seconds
                (papers_dir / f"{paper['id'].replace('/', '_')}.txt").write_text(
                    page_text(client, paper["id"]))
                truth[paper["id"]] = paper
                print(paper["id"], paper["primary_category"], paper["title"][:60])
            time.sleep(3)
    (HERE / "inputs" / "ground_truth.json").write_text(json.dumps(truth, indent=2) + "\n")
    print(f"{len(truth)} papers")


if __name__ == "__main__":
    main()
