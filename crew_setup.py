import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

# =========================================================
# MODEL INITIALIZATION (Jalan Tikus / Groq via OpenAI endpoint)
# Trik ini dipakai buat ngelewatin bug "cache_breakpoint" dari LiteLLM
# =========================================================

# Model 1: Llama 3.3 70B (High reasoning, used for Agent 1 Data Extraction)
llm_llama = LLM(
    model="openai/llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# Model 2: Mixtral 8x7B (Great for NLP Sentiment & Evaluation, used for Agents 2, 3, & 4)
llm_mixtral = LLM(
    model="openai/llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

def read_pdf_content(file_path):
    """
    Utility function to load and extract text content from local PDF files.
    """
    if not os.path.exists(file_path):
        return "Document file not found."
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    return "\n".join([doc.page_content for doc in docs])

def run_multi_agent_analysis(ticker):
    """
    Executes the multi-agent sequential pipeline combining Llama and Mixtral models,
    including an independent Evaluator Model (Agent 4) for quality assurance.
    """
    fin_pdf_path = f"data/financials/{ticker}.pdf"
    news_pdf_path = f"data/news/{ticker}_news.pdf"

    # Extract raw text from target documents
    fin_text = read_pdf_content(fin_pdf_path)
    news_text = read_pdf_content(news_pdf_path)

    # -------------------------------------------------------------
    # Agent 1: Financial Data Extractor (Divisi Keuangan - Llama 3.3)
    # -------------------------------------------------------------
    extractor = Agent(
        role="Financial Data Extractor",
        goal="Extract key numerical metrics from raw financial statements accurately.",
        backstory="Senior corporate accountant specialized in reading Indonesian IDX annual report PDFs without adding speculative bias.",
        verbose=True,
        llm=llm_llama
    )

    # -------------------------------------------------------------
    # Agent 2: Market Sentiment Analyst (Divisi Riset Pasar - Mixtral)
    # -------------------------------------------------------------
    sentiment_analyst = Agent(
        role="Market Sentiment Analyst",
        goal="Analyze market news text to assess sentiment tone and assign sentiment scores.",
        backstory="Quantitative market research analyst skilled at detecting market psychology and sentiment polarity from news headlines.",
        verbose=True,
        llm=llm_mixtral
    )

    # -------------------------------------------------------------
    # Agent 3: Chief Investment Officer (Divisi Komite Investasi - Mixtral)
    # -------------------------------------------------------------
    strategist = Agent(
        role="Chief Investment Officer",
        goal="Synthesize financial metrics and sentiment score to produce a final investment recommendation.",
        backstory="Veteran portfolio manager who makes data-driven BUY/HOLD/SELL decisions by balancing fundamentals with market sentiment.",
        verbose=True,
        llm=llm_mixtral
    )

    # -------------------------------------------------------------
    # Agent 4: System Evaluator Model (Evaluator Model - Soal Ujian Poin 4 - Mixtral)
    # -------------------------------------------------------------
    evaluator = Agent(
        role="System Evaluator & Quality Assurance",
        goal="Evaluate accuracy, check for hallucinations, and rate explanation clarity of the investment report.",
        backstory="Independent AI Systems Auditor specialized in validating financial outputs and detecting hallucinated facts in RAG pipelines.",
        verbose=True,
        llm=llm_mixtral
    )

    # -------------------------------------------------------------
    # TASKS DEFINITION
    # -------------------------------------------------------------
    task_extract = Task(
        description=f"Analyze the following financial report document:\n{fin_text[:20000]}\nExtract: Total Revenue, Net Profit Margin, and Debt Status for {ticker} in bullet points.",
        expected_output="Structured bullet points summarizing extracted financial figures.",
        agent=extractor
    )

    task_sentiment = Task(
        description=f"Analyze the following news text:\n{news_text}\nDetermine market sentiment for {ticker}. Provide a score between -1.0 (Very Bearish) and +1.0 (Very Bullish) with a brief justification in Indonesian.",
        expected_output="Sentiment score and short summary of market news sentiment.",
        agent=sentiment_analyst
    )

    task_strategy = Task(
        description=f"Based on extracted financial figures from Agent 1 and market sentiment from Agent 2 for ticker {ticker}, synthesize a comprehensive Investment Report in Indonesian. State a clear recommendation (BUY / HOLD / SELL) and include a Risk Assessment.",
        expected_output="Final investment recommendation report in structured Markdown format.",
        agent=strategist
    )

    task_evaluate = Task(
        description=(
            f"Review the final report produced by Agent 3 for ticker {ticker} against raw source inputs.\n"
            "Evaluate and score the system performance based on:\n"
            "1. Accuracy & Hallucination Check (1-10): Are figures strictly aligned with raw sources?\n"
            "2. Effectiveness & Explainability (1-10): Is the BUY/HOLD/SELL decision logically explained?\n"
            "3. Efficiency (1-10): Is the output concise without unnecessary repetition?\n"
            "Provide a final Audit Summary Table in Markdown with a PASSED/FAILED status."
        ),
        expected_output="A structured Evaluation Audit Report containing scores for Accuracy, Hallucination Check, Explainability, and Efficiency.",
        agent=evaluator
    )

    # Assemble crew with 4 agents in sequential workflow
    crew = Crew(
        agents=[extractor, sentiment_analyst, strategist, evaluator],
        tasks=[task_extract, task_sentiment, task_strategy, task_evaluate],
        process=Process.sequential
    )

# Execute workflow and return final output
    crew.kickoff()
    
    # Kita gabungin output dari Task 3 (Agent 3) dan Task 4 (Agent 4)
    final_display = f"""
### Laporan Rekomendasi Investasi (By Agent 3: Chief Investment Officer)
{task_strategy.output.raw}

---

### Hasil Audit & Evaluasi (By Agent 4: Evaluator Model)
{task_evaluate.output.raw}
"""
    return final_display