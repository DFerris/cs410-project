# Manually collected documents

`www.carync.gov` blocks automated clients (HTTP 403 from its CDN, even for
`robots.txt`), so LocalLens does not crawl it. Instead, collect documents by hand:

1. Open the page or PDF in a normal browser.
2. Save it into `data/manual/files/` (HTML: "Save Page As → Webpage, HTML only"; PDFs: download).
3. Add a row to `manifest.csv`:

   | column   | meaning                                                   |
   |----------|-----------------------------------------------------------|
   | file     | filename inside `files/`                                  |
   | url      | the original public URL (used for result links)           |
   | title    | optional; extracted from the document if blank            |
   | category | e.g. roads, greenways, sidewalks, parks, stormwater, construction |

4. Run `python -m locallens collect --manual`.
