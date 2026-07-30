import streamlit as st
from crew_setup import run_multi_agent_analysis

# Configure Streamlit page layout
st.set_page_config(page_title="FinAgent-X Multi-Agent RAG", layout="wide")

st.title("📈 FinAgent-X: Enterprise Multi-Agent Financial Analyst")
st.caption("Powered by Heterogeneous Multi-Model Groq LPU: Llama 3.3 70B (Agent 1) & Llama 3.1 8B (Agent 2, 3, & 4)")

# Sidebar navigation
st.sidebar.header("Execution Panel")
EMITEN_LIST = ["BBRI", "BBCA", "BMRI", "BBNI", "TLKM", "GOTO", "ASII", "UNVR", "ADRO", "ANTM"]
selected_ticker = st.sidebar.selectbox("Select Target Enterprise Ticker:", EMITEN_LIST)

run_btn = st.sidebar.button("Run Multi-Agent Analysis + Evaluator", type="primary")

if run_btn:
    st.info(f"⏳ Executing 4-Agent Pipeline for **${selected_ticker}**...")
    
    with st.spinner("Collaborating Agents: Extractor ➔ Sentiment ➔ Strategist ➔ Evaluator Model..."):
        try:
            report = run_multi_agent_analysis(selected_ticker)
            
            st.success("✅ Multi-Agent Pipeline Execution & Quality Audit Complete!")
            st.markdown("### 📊 Enterprise Investment & Evaluation Report")
            st.markdown(str(report))
        except Exception as e:
            st.error(f"An error occurred during execution: {e}")
else:
    st.info("Select a stock ticker from the sidebar and click the button to start the multi-agent execution.")  