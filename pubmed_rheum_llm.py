"""PubMed query script for rheumatology + LLMs.

This script searches PubMed, extracts metadata into a CSV, and downloads
free full-text PDFs for PMCID-backed articles.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import time
from typing import Iterable, Optional
import xml.etree.ElementTree as ET

import pandas as pd
import requests


PUBMED_SEARCH_QUERY = (
    "(rheumatology[MeSH Terms] OR \"rheumatic diseases\"[MeSH Terms] OR "
    "rheumatology[tiab] OR rheumatic[tiab] "
    " OR arthritis[MeSH Terms] OR arthritis[tiab] "
    " OR \"systemic lupus erythematosus\"[MeSH Terms] OR lupus[tiab] "
    " OR \"spondylarthropathies\"[MeSH Terms] OR spondyloarthritis[tiab] "
    " OR vasculitis[tiab] OR myositis[tiab]) "
    "AND "
    "(\"large language model*\"[tiab] OR \"language model*\"[tiab] "
    " OR \"generative AI\"[tiab] OR \"generative artificial intelligence\"[tiab] "
    " OR ChatGPT[tiab] OR GPT[tiab] OR \"GPT-4\"[tiab] OR \"GPT-3\"[tiab] OR "
    "\"Claude\"[tiab] OR \"Gemini\"[tiab] "
    " OR chatbot*[tiab] OR \"conversational agent*\"[tiab]) "
    "AND "
    "(\"2022/11/01\"[Date - Publication] : \"3000\"[Date - Publication]) "
    "NOT "
    "(review[Publication Type] OR \"systematic review\"[Publication Type] "
    " OR meta-analysis[Publication Type] "
    " OR review[ti] OR \"systematic review\"[ti] OR meta-analysis[ti] "
    " OR \"scoping review\"[ti] OR \"narrative review\"[ti])"
)

NCBI_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


@dataclasses.dataclass
class ArticleRecord:
    pmid: str
    doi: str
    article_type: str
    title: str
    keywords: str
    abstract: str
    language: str
    volume: str
    issue: str
    pages: str
    citation: str
    pmcrefcount: str
    authors: str
    first_author: str
    journal: str
    publication_year: str
    create_date: str
    pmcid: str
    nihms_id: str

    def as_dict(self) -> dict[str, str]:
        return {
            "PMID": self.pmid,
            "DOI": self.doi,
            "Article_type": self.article_type,
            "Title": self.title,
            "Keywords": self.keywords,
            "Abstract": self.abstract,
            "Language": self.language,
            "Volume": self.volume,
            "Issue": self.issue,
            "Pages": self.pages,
            "Citation": self.citation,
            "Pmcrefcount": self.pmcrefcount,
            "Authors": self.authors,
            "First Author": self.first_author,
            "Journal/Book": self.journal,
            "Publication Year": self.publication_year,
            "Create Date": self.create_date,
            "PMCID": self.pmcid,
            "NIHMS ID": self.nihms_id,
        }


def _request(session: requests.Session, url: str, params: dict[str, str]) -> requests.Response:
    response = session.get(url, params=params, timeout=60)
    response.raise_for_status()
    return response


def esearch_pubmed(
    session: requests.Session,
    query: str,
    retmax: int,
    email: str,
    api_key: Optional[str],
) -> list[str]:
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": str(retmax),
        "retmode": "json",
        "email": email,
    }
    if api_key:
        params["api_key"] = api_key
    response = _request(session, f"{NCBI_BASE}/esearch.fcgi", params)
    data = response.json()
    return data.get("esearchresult", {}).get("idlist", [])


def _chunks(items: Iterable[str], size: int) -> Iterable[list[str]]:
    batch: list[str] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _text_or_empty(node: Optional[ET.Element]) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.strip()


def _collect_keywords(article: ET.Element) -> str:
    keywords = []
    for keyword in article.findall(".//KeywordList/Keyword"):
        text = _text_or_empty(keyword)
        if text:
            keywords.append(text)
    return "; ".join(keywords)


def _collect_authors(article: ET.Element) -> tuple[str, str]:
    authors = []
    first_author = ""
    for author in article.findall(".//AuthorList/Author"):
        last = _text_or_empty(author.find("LastName"))
        first = _text_or_empty(author.find("ForeName"))
        collective = _text_or_empty(author.find("CollectiveName"))
        if collective:
            name = collective
        elif last or first:
            name = ", ".join([part for part in [last, first] if part])
        else:
            continue
        if not first_author:
            first_author = name
        authors.append(name)
    return "; ".join(authors), first_author


def _collect_article_ids(article: ET.Element) -> dict[str, str]:
    ids = {"doi": "", "pmcid": "", "nihms": ""}
    for article_id in article.findall(".//ArticleIdList/ArticleId"):
        id_type = article_id.attrib.get("IdType", "").lower()
        value = _text_or_empty(article_id)
        if id_type == "doi":
            ids["doi"] = value
        elif id_type == "pmc":
            ids["pmcid"] = value
        elif id_type == "nihms":
            ids["nihms"] = value
    return ids


def _collect_article_types(article: ET.Element) -> str:
    types = []
    for publication_type in article.findall(".//PublicationTypeList/PublicationType"):
        text = _text_or_empty(publication_type)
        if text:
            types.append(text)
    return "; ".join(types)


def _collect_abstract(article: ET.Element) -> str:
    abstract_texts = []
    for abstract in article.findall(".//Abstract/AbstractText"):
        label = abstract.attrib.get("Label", "")
        text = _text_or_empty(abstract)
        if label:
            abstract_texts.append(f"{label}: {text}")
        elif text:
            abstract_texts.append(text)
    return "\n".join(abstract_texts)


def _build_citation(article: ET.Element) -> str:
    journal = _text_or_empty(article.find(".//Journal/Title"))
    year = _text_or_empty(article.find(".//PubDate/Year"))
    volume = _text_or_empty(article.find(".//JournalIssue/Volume"))
    issue = _text_or_empty(article.find(".//JournalIssue/Issue"))
    pages = _text_or_empty(article.find(".//Pagination/MedlinePgn"))
    parts = [part for part in [journal, year] if part]
    citation = "; ".join(parts)
    if volume:
        citation = f"{citation}; {volume}" if citation else volume
    if issue:
        citation = f"{citation}({issue})" if citation else f"({issue})"
    if pages:
        citation = f"{citation}:{pages}" if citation else pages
    return citation


def efetch_pubmed(
    session: requests.Session,
    pmids: list[str],
    email: str,
    api_key: Optional[str],
) -> list[ArticleRecord]:
    if not pmids:
        return []
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "email": email,
    }
    if api_key:
        params["api_key"] = api_key
    response = _request(session, f"{NCBI_BASE}/efetch.fcgi", params)
    root = ET.fromstring(response.text)

    records: list[ArticleRecord] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = _text_or_empty(article.find(".//PMID"))
        title = _text_or_empty(article.find(".//ArticleTitle"))
        language = "; ".join(
            [_text_or_empty(lang) for lang in article.findall(".//Language") if _text_or_empty(lang)]
        )
        volume = _text_or_empty(article.find(".//JournalIssue/Volume"))
        issue = _text_or_empty(article.find(".//JournalIssue/Issue"))
        pages = _text_or_empty(article.find(".//Pagination/MedlinePgn"))
        journal = _text_or_empty(article.find(".//Journal/Title"))
        pub_year = _text_or_empty(article.find(".//PubDate/Year"))
        create_date = _text_or_empty(article.find(".//DateCreated/Year"))
        if create_date:
            month = _text_or_empty(article.find(".//DateCreated/Month"))
            day = _text_or_empty(article.find(".//DateCreated/Day"))
            create_date = "-".join(part for part in [create_date, month, day] if part)

        ids = _collect_article_ids(article)
        authors, first_author = _collect_authors(article)

        record = ArticleRecord(
            pmid=pmid,
            doi=ids["doi"],
            article_type=_collect_article_types(article),
            title=title,
            keywords=_collect_keywords(article),
            abstract=_collect_abstract(article),
            language=language,
            volume=volume,
            issue=issue,
            pages=pages,
            citation=_build_citation(article),
            pmcrefcount=_text_or_empty(article.find(".//MedlineJournalInfo/PmRefCount")),
            authors=authors,
            first_author=first_author,
            journal=journal,
            publication_year=pub_year,
            create_date=create_date,
            pmcid=ids["pmcid"],
            nihms_id=ids["nihms"],
        )
        records.append(record)

    return records


def download_pmc_pdf(
    session: requests.Session,
    pmcid: str,
    output_dir: str,
    email: str,
    api_key: Optional[str],
) -> Optional[str]:
    if not pmcid:
        return None
    filename = f"{pmcid}.pdf"
    filepath = os.path.join(output_dir, filename)
    if os.path.exists(filepath):
        return filepath

    params = {"id": pmcid, "email": email}
    if api_key:
        params["api_key"] = api_key

    pdf_url = f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/pdf/"
    response = session.get(pdf_url, params=params, timeout=60)
    if response.status_code != 200 or "application/pdf" not in response.headers.get("Content-Type", ""):
        return None

    with open(filepath, "wb") as file_handle:
        file_handle.write(response.content)
    return filepath


def build_dataframe(records: list[ArticleRecord]) -> pd.DataFrame:
    data = [record.as_dict() for record in records]
    df = pd.DataFrame(data)
    df = df[
        [
            "PMID",
            "DOI",
            "Article_type",
            "Title",
            "Keywords",
            "Abstract",
            "Language",
            "Volume",
            "Issue",
            "Pages",
            "Citation",
            "Pmcrefcount",
            "Authors",
            "First Author",
            "Journal/Book",
            "Publication Year",
            "Create Date",
            "PMCID",
            "NIHMS ID",
        ]
    ]
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query PubMed and download free full text PDFs.")
    parser.add_argument("--email", required=True, help="Contact email for NCBI requests.")
    parser.add_argument("--api-key", default=os.getenv("NCBI_API_KEY"), help="NCBI API key.")
    parser.add_argument("--retmax", type=int, default=200, help="Maximum number of PMIDs to fetch.")
    parser.add_argument("--batch-size", type=int, default=100, help="PMID batch size for efetch.")
    parser.add_argument("--output-csv", default="pubmed_rheum_llm.csv", help="Output CSV path.")
    parser.add_argument("--download-dir", default="downloads", help="Directory to store PDFs.")
    parser.add_argument("--delay", type=float, default=0.4, help="Delay between API calls in seconds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.download_dir, exist_ok=True)

    session = requests.Session()
    pmids = esearch_pubmed(session, PUBMED_SEARCH_QUERY, args.retmax, args.email, args.api_key)
    if not pmids:
        print("No articles found for query.")
        return

    records: list[ArticleRecord] = []
    for batch in _chunks(pmids, args.batch_size):
        records.extend(efetch_pubmed(session, batch, args.email, args.api_key))
        time.sleep(args.delay)

    df = build_dataframe(records)
    df.to_csv(args.output_csv, index=False, quoting=csv.QUOTE_MINIMAL)

    downloaded = 0
    for record in records:
        if record.pmcid:
            pdf_path = download_pmc_pdf(session, record.pmcid, args.download_dir, args.email, args.api_key)
            if pdf_path:
                downloaded += 1
        time.sleep(args.delay)

    print(f"Saved {len(df)} records to {args.output_csv}.")
    print(f"Downloaded {downloaded} PMC PDFs to {args.download_dir}.")


if __name__ == "__main__":
    main()
