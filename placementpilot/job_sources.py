
"""Fetch jobs from Greenhouse and Lever APIs."""

from html import unescape

import requests
from bs4 import BeautifulSoup

from placementpilot.config import (
    GREENHOUSE_BOARDS,
    LEVER_BOARDS,
    REQUEST_TIMEOUT,
)
from placementpilot.models import Job


def html_to_text(html: str) -> str:
    return BeautifulSoup(
        unescape(html or ""),
        "html.parser"
    ).get_text(" ", strip=True)


def fetch_jobs() -> tuple[list[Job], list[str]]:

    all_jobs = []
    errors = []

    # Greenhouse API
    for company, board in GREENHOUSE_BOARDS.items():

        url = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs"

        try:
            response = requests.get(
                url, timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()

            for item in response.json()["jobs"]:
                all_jobs.append(
                    Job(
                        source="Greenhouse",
                        board=board,
                        job_id=str(item["id"]),
                        company=company,
                        title=item["title"],
                        location=item.get(
                            "location", {}
                        ).get("name", "Unknown"),
                        apply_url=item["absolute_url"],
                    )
                )

        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError,
        ) as error:
            errors.append(f"{company}: {error}")

    # Lever API
    for company, board in LEVER_BOARDS.items():

        url = f"https://api.lever.co/v0/postings/{board}"

        try:
            for page in range(5):

                response = requests.get(
                    url,
                    params={
                        "mode": "json",
                        "limit": 100,
                        "skip": page * 100,
                    },
                    timeout=REQUEST_TIMEOUT,
                )
                response.raise_for_status()

                items = response.json()

                if not isinstance(items, list):
                    raise ValueError("Invalid API response")

                for item in items:
                    all_jobs.append(
                        Job(
                            source="Lever",
                            board=board,
                            job_id=str(item["id"]),
                            company=company,
                            title=item["text"],
                            location=item.get(
                                "categories", {}
                            ).get("location") or "Unknown",
                            apply_url=item["applyUrl"],
                        )
                    )

                if len(items) < 100:
                    break

        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError,
        ) as error:
            errors.append(f"{company}: {error}")

    unique_jobs = {job.key: job for job in all_jobs}

    return list(unique_jobs.values()), errors


def fetch_job_description(job: Job) -> str:

    if job.source == "Greenhouse":

        url = (
            f"https://boards-api.greenhouse.io/v1/"
            f"boards/{job.board}/jobs/{job.job_id}"
        )

        response = requests.get(
            url, timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()

        return html_to_text(
            response.json().get("content", "")
        )

    if job.source == "Lever":

        url = (
            f"https://api.lever.co/v0/postings/"
            f"{job.board}/{job.job_id}"
        )

        response = requests.get(
            url,
            params={"mode": "json"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        item = response.json()

        text = item.get("descriptionPlain", "")

        for section in item.get("lists", []):
            text += "\n" + section.get("text", "")
            text += "\n" + html_to_text(
                section.get("content", "")
            )

        text += "\n" + item.get("additionalPlain", "")

        return text.strip()

    raise ValueError(
        f"Unknown job source: {job.source}"
    )
