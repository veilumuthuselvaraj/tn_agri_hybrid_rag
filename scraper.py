import os
import re
import requests
from bs4 import BeautifulSoup
import html2text

URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
OUTPUT_PATH = "data/schemes.md"

def scrape_tnau_schemes(url: str = URL, output_path: str = OUTPUT_PATH) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }

    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or "utf-8"

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove non-content elements
    for tag in soup(["script", "style", "noscript", "iframe"]):
        tag.decompose()

    # Convert HTML to Markdown while preserving tables
    converter = html2text.HTML2Text()
    converter.ignore_links = True
    converter.ignore_images = True
    converter.body_width = 0  # Prevent awkward mid-sentence line wraps
    markdown_text = converter.handle(str(soup.body or soup))

    # Clean excessive whitespace and repeated navigation noise
    markdown_text = re.sub(r"\n{3,}", "\n\n", markdown_text)
    markdown_text = re.sub(r"^\s*Top\s*$", "", markdown_text, flags=re.MULTILINE)
    markdown_text = markdown_text.strip()

    header = (
        "# Tamil Nadu Agriculture Schemes (Paddy) — TNAU Agritech Portal\n\n"
        f"**Source:** {url}\n\n---\n\n"
    )
    final_md = header + markdown_text

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_md)

    print(f"Saved cleaned Markdown ({len(final_md)} chars) to {output_path}")
    return output_path

if __name__ == "__main__":
    scrape_tnau_schemes()