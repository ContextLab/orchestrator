"""Research tools, run for real: arXiv, Semantic Scholar, Crossref and Hugging Face (marked network).

A service that rate-limits (429) or fails (5xx) makes a network test skip with that reason; any other
failure is a failure, and no test passes without having checked a real answer."""

import asyncio
import re
import time

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError, research

NEW_TOOLS = ["arxiv_search", "semantic_scholar_search", "fetch_paper", "check_citation",
             "dataset_search", "download_dataset"]
SERVICE_DOWN = re.compile(r"rate limit|HTTP 5\d\d|\b429\b", re.IGNORECASE)


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(tmp_path)


def call(ctx, tool, **args):
    """Run a tool; a service that is rate limited or down skips the test, with its message."""
    try:
        return asyncio.run(BUILTIN_TOOLS[tool].fn(ctx, **args))
    except ToolError as exc:
        if SERVICE_DOWN.search(str(exc)):
            pytest.skip(f"{tool}: the service is unavailable right now: {exc}")
        raise


# ------------------------------------------------------------------ registration
def test_tools_are_registered_and_none_runs_code():
    for name in NEW_TOOLS:
        assert name in BUILTIN_TOOLS, name
    assert not CODE_TOOLS & set(NEW_TOOLS)  # data and PDFs are read, never run
    assert research.CODE == set()


# ------------------------------------------------------------------ pure pieces
@pytest.mark.parametrize("query, expected", [
    ("attention is all you need", 'all:"attention is all you need"'),
    ('"sparse autoencoder" OR "sparse autoencoders" OR mechanistic interpretability',
     'all:"sparse autoencoder" OR all:"sparse autoencoders" OR all:"mechanistic interpretability"'),
    ("grid cells, place cells", 'all:"grid cells" OR all:"place cells"'),
])
def test_arxiv_query_joins_phrases_with_or(query, expected):
    assert research._arxiv_query(query) == expected


@pytest.mark.parametrize("raw, expected", [
    ("1706.03762", "1706.03762"),
    ("1706.03762v7", "1706.03762"),
    ("arXiv:1706.03762", "1706.03762"),
    ("https://arxiv.org/abs/1706.03762v2", "1706.03762"),
    ("https://arxiv.org/pdf/1706.03762.pdf", "1706.03762"),
    ("hep-th/9901001", "hep-th/9901001"),
    ("10.48550/arXiv.1706.03762", "1706.03762"),
    ("10.7554/eLife.12345", None),
    ("not an id", None),
])
def test_arxiv_id_recognises_every_spelling(raw, expected):
    assert research._arxiv_id(raw) == expected


def test_title_similarity_ignores_case_and_punctuation():
    assert research._title_similarity("Attention Is All You Need", "attention is all you need!") == 1.0
    assert research._title_similarity("Attention Is All You Need", "Deep Residual Learning") < 0.5


def test_citation_score_rewards_agreement_and_punishes_disagreement():
    paper = {"title": "Deep Residual Learning for Image Recognition", "year": 2016,
             "authors": ["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"], "doi": None}
    exact = research._citation_score("Deep Residual Learning for Image Recognition",
                                     ["He, K.", "Zhang, X."], 2016, paper)
    assert exact == 1.0
    wrong_year = research._citation_score("Deep Residual Learning for Image Recognition",
                                          ["He, K."], 2005, paper)
    wrong_authors = research._citation_score("Deep Residual Learning for Image Recognition",
                                             ["Smith, J."], 2016, paper)
    title_only = research._citation_score("Deep Residual Learning for Image Recognition", None, None, paper)
    assert title_only == 1.0
    assert wrong_year < 0.9 and wrong_authors < 0.9
    off_by_one = research._citation_score("Deep Residual Learning for Image Recognition", None, 2015, paper)
    assert wrong_year < off_by_one < 1.0  # a preprint a year earlier is nearly right
    assert 0.0 <= wrong_year <= 1.0


# ------------------------------------------------------------------ argument errors (no network)
@pytest.mark.parametrize("tool, args, match", [
    ("arxiv_search", {"query": "x", "max_results": 0}, "max_results"),
    ("arxiv_search", {"query": "x", "max_results": 500}, "max_results"),
    ("arxiv_search", {"query": "x", "sort": "newest"}, "sort"),
    ("arxiv_search", {"query": "  "}, "query"),
    ("semantic_scholar_search", {"query": "x", "limit": 0}, "limit"),
    ("semantic_scholar_search", {"query": ""}, "query"),
    ("fetch_paper", {"id_or_doi": "not an id"}, "arXiv id or a DOI"),
    ("fetch_paper", {"id_or_doi": "1706.03762", "first_page": 0}, "first_page"),
    ("check_citation", {"title": " "}, "title"),
    ("dataset_search", {"query": "iris", "source": "kaggle"}, "huggingface"),
    ("dataset_search", {"query": "iris", "limit": 0}, "limit"),
    ("download_dataset", {"id": "a/b", "source": "kaggle", "path": "d"}, "huggingface"),
    ("download_dataset", {"id": "https://evil/x", "path": "d"}, "dataset id"),
    ("download_dataset", {"id": "iris", "path": "d"}, "dataset id"),
    ("download_dataset", {"id": "../secrets/x", "path": "d"}, "dataset id"),
    ("download_dataset", {"id": "org/..", "path": "d"}, "dataset id"),
    ("download_dataset", {"id": ".hidden/x", "path": "d"}, "dataset id"),
    ("download_dataset", {"id": "org/.x", "path": "d"}, "dataset id"),
    ("download_dataset", {"id": "a/b", "path": "../out"}, "outside the workspace"),
    ("download_dataset", {"id": "a/b", "path": "d", "max_mb": 0}, "max_mb"),
])
def test_bad_arguments_are_tool_errors(ctx, tool, args, match):
    with pytest.raises(ToolError, match=match):
        asyncio.run(BUILTIN_TOOLS[tool].fn(ctx, **args))


# ------------------------------------------------------------------ arXiv
@pytest.mark.network
def test_arxiv_search_finds_attention_is_all_you_need(ctx):
    papers = call(ctx, "arxiv_search", query="attention is all you need", max_results=10)["papers"]
    print([(p["id"], p["title"][:50]) for p in papers])
    assert papers, "arXiv answered with no papers for a famous title"
    hit = next((p for p in papers if p["id"] == "1706.03762"), None)
    assert hit is not None, [p["id"] for p in papers]
    assert hit["title"] == "Attention Is All You Need"
    assert "Vaswani" in " ".join(hit["authors"]) and hit["published"].startswith("2017-06-12")
    assert "Transformer" in hit["summary"]
    assert hit["pdf_url"].startswith("https://arxiv.org/pdf/1706.03762")
    assert set(hit) == {"id", "title", "authors", "published", "summary", "pdf_url"}


@pytest.mark.network
def test_arxiv_search_or_phrases_sort_and_etiquette(ctx):
    started = time.monotonic()
    by_date = call(ctx, "arxiv_search", query='"sparse autoencoder" OR "sparse autoencoders"',
                   max_results=5, sort="date")["papers"]
    relevant = call(ctx, "arxiv_search", query="sparse autoencoders", max_results=5)["papers"]
    elapsed = time.monotonic() - started
    assert len(by_date) == 5 and len(relevant) == 5
    stamps = [p["published"] for p in by_date]
    assert stamps == sorted(stamps, reverse=True), stamps
    assert elapsed >= research.ARXIV_DELAY_S - 0.5, f"two arXiv calls only {elapsed:.1f} s apart"


@pytest.mark.network
def test_arxiv_search_nothing_matches_is_an_empty_list(ctx):
    assert call(ctx, "arxiv_search", query="qzxvvrrqnotaword8812 zzkqxwv99")["papers"] == []


# ------------------------------------------------------------------ Semantic Scholar
@pytest.mark.network
def test_semantic_scholar_finds_a_known_paper(ctx):
    papers = call(ctx, "semantic_scholar_search", query="Attention Is All You Need", limit=5)["papers"]
    print(papers[:2])
    hit = next((p for p in papers if p["title"].lower() == "attention is all you need"), None)
    assert hit is not None, [p["title"] for p in papers]
    assert hit["year"] == 2017 and hit["citation_count"] > 10_000
    assert any("Vaswani" in a for a in hit["authors"])
    assert hit["paper_id"] and set(hit) == {"paper_id", "title", "year", "authors", "venue",
                                            "citation_count", "doi"}


@pytest.mark.network
def test_semantic_scholar_bogus_key_fails_without_echoing_it(ctx, monkeypatch):
    key = "bogus-semantic-scholar-key-0123456789"
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", key)
    with pytest.raises(ToolError) as caught:
        asyncio.run(BUILTIN_TOOLS["semantic_scholar_search"].fn(ctx, query="transformer", limit=1))
    print(caught.value)
    assert key not in str(caught.value)
    assert "SEMANTIC_SCHOLAR_API_KEY" in str(caught.value) or "rate" in str(caught.value).lower()


# ------------------------------------------------------------------ fetch_paper
@pytest.mark.network
def test_fetch_paper_arxiv_text_and_page_range(ctx, tmp_path):
    paper = call(ctx, "fetch_paper", id_or_doi="1706.03762")
    print(paper["title"], paper["source_url"], paper["pages"], len(paper["text"]))
    assert paper["title"] == "Attention Is All You Need"
    assert paper["source_url"].startswith("https://arxiv.org/pdf/1706.03762")
    assert paper["pages"] == 15
    assert "Transformer" in paper["text"]
    assert 0 < len(paper["text"]) <= 20_000 and paper["truncated"] is True  # 15 pages: cut, and says so
    later = call(ctx, "fetch_paper", id_or_doi="https://arxiv.org/abs/1706.03762v7", first_page=13,
                 last_page=15)
    assert later["pages"] == 15 and "Attention Visualizations" in later["text"]
    assert not list(tmp_path.rglob("*.pdf")), "the downloaded PDF was left in the workspace"


@pytest.mark.network
def test_fetch_paper_doi_open_access(ctx, tmp_path):
    paper = call(ctx, "fetch_paper", id_or_doi="https://doi.org/10.7554/eLife.12345")
    print(paper["title"], paper["source_url"], paper["pages"])
    assert "serine hydrolases" in paper["title"]
    assert paper["source_url"].endswith(".pdf") and paper["pages"] > 3
    assert "serine hydrolase" in paper["text"].lower()
    assert not list(tmp_path.rglob("*.pdf"))


@pytest.mark.network
def test_fetch_paper_doi_without_open_pdf_and_unknown_ids_fail_clearly(ctx):
    with pytest.raises(ToolError, match="DOI"):
        asyncio.run(BUILTIN_TOOLS["fetch_paper"].fn(ctx, id_or_doi="10.9999/definitely.not.a.doi"))
    with pytest.raises(ToolError, match="arXiv"):
        asyncio.run(BUILTIN_TOOLS["fetch_paper"].fn(ctx, id_or_doi="1706.99999"))


# ------------------------------------------------------------------ check_citation
@pytest.mark.network
def test_check_citation_real_citation_is_found(ctx):
    result = call(ctx, "check_citation", title="Deep Residual Learning for Image Recognition",
                  authors=["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"], year=2016)
    print(result)
    assert result["found"] is True and result["score"] > 0.9
    assert result["match"]["title"].lower().startswith("deep residual learning")
    assert result["match"]["year"] in (2015, 2016) and result["match"]["doi"]
    assert any("He" in a for a in result["match"]["authors"])


@pytest.mark.network
def test_check_citation_preprint_only_paper_is_found(ctx):
    result = call(ctx, "check_citation", title="Language Models are Few-Shot Learners",
                  authors=["Tom Brown"], year=2020)
    print(result)
    assert result["found"] is True and result["score"] > 0.9


@pytest.mark.network
@pytest.mark.parametrize(("title", "authors", "year"), [
    ("Attention is all you need", ["Vaswani"], 2017),
    ("A context maintenance and retrieval model of organizational processes in free recall",
     ["Polyn", "Norman", "Kahana"], 2009),
    ("Deep Residual Learning for Image Recognition", ["He", "Zhang", "Ren", "Sun"], 2016),
])
def test_check_citation_matches_a_record_of_the_cited_year(ctx, title, authors, year):
    """Crossref holds later records with the same title and authors (for "Attention is all you need",
    2025 records with DOIs 10.65215/...): the match is a record of the cited year (one year apart
    allowed, as for a preprint), not one with the closest title alone."""
    result = call(ctx, "check_citation", title=title, authors=authors, year=year)
    print(result)
    assert result["found"] is True and result["score"] > 0.9
    assert abs(result["match"]["year"] - year) <= 1, result["match"]
    assert result["match"]["doi"] and not result["match"]["doi"].startswith("10.65215/")


@pytest.mark.network
def test_check_citation_made_up_title_is_not_found(ctx):
    result = call(ctx, "check_citation", title="Quantum Gravitational Lensing of Sleeping Marmots "
                                               "in Recursive Banana Topologies",
                  authors=["Zebediah Quillfeather"], year=2019)
    print(result)
    assert result["found"] is False and result["match"] is None and result["score"] < 0.85


@pytest.mark.network
def test_check_citation_wrong_year_and_authors_lower_the_score(ctx):
    right = call(ctx, "check_citation", title="Deep Residual Learning for Image Recognition",
                 authors=["Kaiming He"], year=2016)
    wrong = call(ctx, "check_citation", title="Deep Residual Learning for Image Recognition",
                 authors=["Zebediah Quillfeather"], year=1999)
    assert wrong["score"] < right["score"] and wrong["found"] is False


# ------------------------------------------------------------------ Hugging Face datasets
@pytest.mark.network
def test_dataset_search_finds_iris(ctx):
    found = call(ctx, "dataset_search", query="iris", limit=20)["datasets"]
    print([d["id"] for d in found][:8])
    assert found and all({"id", "downloads", "likes", "tags"} <= set(d) for d in found)
    assert any(d["id"] == "scikit-learn/iris" for d in found), [d["id"] for d in found]


@pytest.mark.network
def test_dataset_search_nothing_matches_is_an_empty_list(ctx):
    assert call(ctx, "dataset_search", query="qzxvvrrqnotaword8812zzkqxwv99")["datasets"] == []


@pytest.mark.network
def test_download_dataset_iris_train_split(ctx, tmp_path):
    result = call(ctx, "download_dataset", id="scikit-learn/iris", split="train", path="data/iris")
    print(result)
    assert result["rows"] == 150 and result["path"] == "data/iris"
    assert result["files"] == ["data/iris/train.parquet"]
    table = asyncio.run(BUILTIN_TOOLS["read_table"].fn(ctx, path=result["files"][0], limit=3))
    assert table["total_rows"] == 150 and "SepalLengthCm" in table["columns"]
    assert (tmp_path / "data/iris/train.parquet").is_file()


@pytest.mark.network
def test_download_dataset_all_splits_and_unknown_things(ctx):
    result = call(ctx, "download_dataset", id="scikit-learn/iris", path="iris-all")
    assert result["rows"] == 150 and result["files"] == ["iris-all/train.parquet"]
    with pytest.raises(ToolError, match="split.*train"):  # names the splits that do exist
        asyncio.run(BUILTIN_TOOLS["download_dataset"].fn(
            ctx, id="scikit-learn/iris", split="nope", path="x"))
    with pytest.raises(ToolError, match="not found|dataset_search"):
        asyncio.run(BUILTIN_TOOLS["download_dataset"].fn(
            ctx, id="scikit-learn/definitely-not-a-dataset-8812", path="y"))


@pytest.mark.network
def test_download_dataset_size_cap_refuses_before_downloading(ctx, tmp_path):
    with pytest.raises(ToolError, match="max_mb"):
        asyncio.run(BUILTIN_TOOLS["download_dataset"].fn(ctx, id="scikit-learn/iris", path="big",
                                                         max_mb=0.000001))
    assert not (tmp_path / "big").exists()


@pytest.mark.network
def test_download_dataset_never_runs_a_loading_script(ctx, tmp_path):
    # the repo holds dataset_with_script.py beside two text files; the script is only a file here:
    # the dataset is read with the plain text loader (one "text" column), never by running the script
    result = call(ctx, "download_dataset", id="hf-internal-testing/dataset_with_script", path="script")
    table = asyncio.run(BUILTIN_TOOLS["read_table"].fn(ctx, path=result["files"][0]))
    print(result, table["columns"])
    assert table["columns"] == ["text"] and result["rows"] == 5


def test_foreign_data_files_are_found_in_a_dataset_card():
    card = {"configs": [
        {"config_name": "own", "data_files": [{"split": "train", "path": "data/train-*"}, "data/x.csv"]},
        {"config_name": "other", "data_files": {"train": "hf://datasets/someone/else@main/a.parquet"}},
        {"config_name": "url", "data_files": "https://example.com/a.csv"},
        {"config_name": "up", "data_files": ["../outside/a.csv"]}]}
    assert research._foreign_data_files(card) == [
        "hf://datasets/someone/else@main/a.parquet", "https://example.com/a.csv", "../outside/a.csv"]
    own = {"configs": [{"config_name": "default", "data_files": [{"split": "train", "path": "Iris.csv"}]}]}
    assert research._foreign_data_files(own) == [] and research._foreign_data_files({}) == []


@pytest.mark.network
def test_download_dataset_ignores_a_local_folder_with_the_ids_name(ctx, tmp_path, monkeypatch):
    decoy = tmp_path / "scikit-learn" / "iris"
    decoy.mkdir(parents=True)
    (decoy / "decoy.csv").write_text("a,b\n1,2\n3,4\n5,6\n")
    monkeypatch.chdir(tmp_path)  # datasets would load ./scikit-learn/iris if it saw it first
    result = call(ctx, "download_dataset", id="scikit-learn/iris", path="out")
    assert result["rows"] == 150, result
    assert not list((tmp_path / ".scratch").glob("hf-*")), "the scratch download was left behind"


@pytest.mark.network
def test_download_dataset_over_the_cap_leaves_nothing_behind(ctx, tmp_path):
    with pytest.raises(ToolError, match="max_mb"):
        asyncio.run(BUILTIN_TOOLS["download_dataset"].fn(ctx, id="scikit-learn/iris", path="o",
                                                         max_mb=0.001))
    assert not (tmp_path / "o").exists() and not list(tmp_path.glob(".scratch/hf-*"))


@pytest.mark.parametrize("data_dir", ["../outside", "/abs/path", "~/secrets", "~", "hf://datasets/a/b",
                                      "data/../../outside", "C:\\Users\\x", "\\\\server\\share"])
def test_card_data_dir_that_leaves_the_dataset_is_refused(data_dir):
    card = {"configs": [{"config_name": "default", "data_dir": data_dir}]}
    assert research._foreign_data_files(card) == [data_dir]
    assert research._foreign_data_files({"configs": [{"config_name": "d", "data_dir": "data/sub"}]}) == []


def _local_dataset(tmp_path, readme_config):
    """A downloaded-dataset folder as the tool lays it out, a secret CSV beside it, outside."""
    repo = tmp_path / "scratch"
    (repo / "data").mkdir(parents=True)
    (repo / "data" / "own.csv").write_text("x\n1\n2\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.csv").write_text("secret\nhunter2\n")
    (repo / "README.md").write_text(f"---\nconfigs:\n- config_name: default\n{readme_config}---\n")
    return repo, outside


@pytest.mark.parametrize("how", ["relative", "absolute"])
def test_builder_refuses_a_data_dir_outside_the_folder(tmp_path, how):
    datasets = pytest.importorskip("datasets")
    repo, outside = _local_dataset(tmp_path, "")
    target = "../outside" if how == "relative" else str(outside)
    (repo / "README.md").write_text(
        f"---\nconfigs:\n- config_name: default\n  data_dir: {target}\n---\n")
    with pytest.raises(ToolError, match="outside the dataset"):
        research._open_builder(datasets, repo, None, str(tmp_path / "cache"))
    assert not (tmp_path / "cache").exists() or not list((tmp_path / "cache").rglob("*.arrow"))


def test_builder_refuses_data_files_outside_the_folder(tmp_path):
    datasets = pytest.importorskip("datasets")
    repo, outside = _local_dataset(tmp_path, "")
    (repo / "README.md").write_text(
        f"---\nconfigs:\n- config_name: default\n  data_files:\n  - split: train\n"
        f"    path: {outside}/secret.csv\n---\n")
    with pytest.raises(ToolError, match="outside the dataset"):
        research._open_builder(datasets, repo, None, str(tmp_path / "cache"))


def test_builder_accepts_the_datasets_own_data_dir(tmp_path):
    datasets = pytest.importorskip("datasets")
    repo, _ = _local_dataset(tmp_path, "")
    (repo / "README.md").write_text("---\nconfigs:\n- config_name: default\n  data_dir: data\n---\n")
    builder = research._open_builder(datasets, repo, None, str(tmp_path / "cache"))
    builder.download_and_prepare()
    assert builder.as_dataset(split="train").num_rows == 2
