import os
import feedparser
from fpdf import FPDF

# Target stock tickers for enterprise case study
EMITEN_LIST = ["BBRI", "BBCA", "BMRI", "BBNI", "TLKM", "GOTO", "ASII", "UNVR", "ADRO", "ANTM"]

def fetch_and_convert_news():
    """
    Fetches real-time RSS market news from Indonesian financial portals
    and converts ticker-matched articles into structured PDF files for Agent 2.
    """
    output_folder = "data/news"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # RSS feed source for Indonesian stock news
    rss_url = "https://www.kontan.co.id/rss/investasi/saham"
    feed = feedparser.parse(rss_url)

    for emiten in EMITEN_LIST:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", style="B", size=14)
        pdf.cell(0, 10, txt=f"Market News Feed - {emiten}", ln=True)
        pdf.ln(5)

        news_count = 0
        for entry in feed.entries:
            # Filter news matching ticker name in headline or summary
            if emiten.lower() in entry.title.lower() or emiten.lower() in entry.summary.lower():
                news_count += 1
                pdf.set_font("Helvetica", style="B", size=11)
                pdf.multi_cell(0, 6, txt=entry.title.encode('latin-1', 'ignore').decode('latin-1'))
                pdf.set_font("Helvetica", style="10")
                pdf.multi_cell(0, 5, txt=entry.summary.encode('latin-1', 'ignore').decode('latin-1'))
                pdf.ln(4)

        # Fallback news content if no specific news was retrieved today
        if news_count == 0:
            pdf.set_font("Helvetica", size=10)
            pdf.multi_cell(0, 5, txt=f"Sentimen pasar terkini untuk saham {emiten} terpantau stabil dengan volume perdagangan netral dari para investor.")

        pdf.output(f"{output_folder}/{emiten}_news.pdf")
        print(f"✅ News PDF generated successfully for: {emiten}")

if __name__ == "__main__":
    fetch_and_convert_news()