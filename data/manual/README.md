# Manually collected documents

Use this for documents the crawler can't reach, such as a PDF found through a
search engine, or a page on a site that blocks automated clients.

1. Open the page or PDF in a normal browser.
2. Save it into `data/manual/files/` (HTML: "Save Page As → Webpage, HTML only"; PDFs: download).
3. Add a row to `manifest.csv`:

   | column   | meaning                                                   |
   |----------|-----------------------------------------------------------|
   | file     | filename inside `files/`                                  |
   | url      | the original public URL (used for result links)           |
   | title    | optional; extracted from the document if blank            |
   | category | e.g. roads, greenways, sidewalks, parks, stormwater, utilities, transit, planning |
   | town     | optional; taken from the URL's host if blank (see `TOWNS` in `locallens/config.py`) |

4. Run `python -m locallens collect --manual`, then `python -m locallens build`.
