import streamlit as st
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv
from openai import OpenAI
from fpdf import FPDF
import os

GPT_MODEL="gpt-4.1-nano"


# -----------------------------------
# Load Environment Variables
# -----------------------------------

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# -----------------------------------
# Page Settings
# -----------------------------------

st.set_page_config(
    page_title="AI Reporting Agent",
    layout="wide"
)

st.title("AI Reporting Agent")

# =====================================
# HELPER FUNCTIONS
# =====================================

def dataframe_to_context(df):

    sample_size = min(50, len(df))

    return df.head(sample_size).to_string()


def generate_ai_summary(df):

    stats = df.describe(include='all').to_string()

    prompt = f"""
    You are a Senior Business Analyst.

    Analyze the following dataset statistics.

    Dataset Statistics:

    {stats}

    Provide:

    1. Executive Summary
    2. Key Findings
    3. Risks
    4. Recommendations

    Write for senior management.
    """

    response = client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


def ask_question(df, question):

    context = dataframe_to_context(df)

    prompt = f"""
    You are an expert Data Analyst.

    Dataset Sample:

    {context}

    User Question:

    {question}

    Answer only using information visible in the dataset sample.
    If information is unavailable, clearly state that.
    """

    response = client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


def detect_kpis(df):

    numeric_cols = df.select_dtypes(
        include=["int64", "float64"]
    ).columns

    return numeric_cols


def create_pdf(summary):

    pdf = FPDF()

    pdf.add_page()

    pdf.set_font(
        "Arial",
        size=12
    )

    pdf.multi_cell(
        0,
        10,
        summary
    )

    pdf.output("AI_Report.pdf")

# =====================================
# FILE UPLOAD
# =====================================

uploaded_file = st.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx"]
)

if uploaded_file:

    try:

        # ============================
        # READ FILE
        # ============================

        if uploaded_file.name.endswith(".csv"):

            df = pd.read_csv(
                uploaded_file
            )

        else:

            df = pd.read_excel(
                uploaded_file
            )

        st.success(
            "File uploaded successfully"
        )

        # ============================
        # EXECUTIVE DASHBOARD
        # ============================

        st.header("Executive Dashboard")

        total_rows = len(df)

        total_columns = len(df.columns)

        total_missing = int(
            df.isnull().sum().sum()
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Rows",
            total_rows
        )

        col2.metric(
            "Columns",
            total_columns
        )

        col3.metric(
            "Missing Values",
            total_missing
        )

        # ============================
        # DATA PREVIEW
        # ============================

        st.header("Data Preview")

        st.dataframe(
            df.head(10)
        )

        # ============================
        # COLUMN INFORMATION
        # ============================

        st.header("Column Information")

        col_info = pd.DataFrame({

            "Column": df.columns,

            "Data Type": df.dtypes.astype(str)

        })

        st.dataframe(col_info)

        # ============================
        # MISSING VALUES
        # ============================

        st.header("Missing Values")

        missing_df = pd.DataFrame({

            "Column": df.columns,

            "Missing Values":
                df.isnull().sum().values

        })

        st.dataframe(missing_df)

        # ============================
        # KPI DETECTION
        # ============================

        st.header("Detected KPIs")

        kpis = detect_kpis(df)

        if len(kpis) > 0:

            kpi_cols = st.columns(
                min(4, len(kpis))
            )

            for idx, kpi in enumerate(
                kpis[:4]
            ):

                value = round(
                    df[kpi].sum(),
                    2
                )

                kpi_cols[idx].metric(
                    kpi,
                    value
                )

        # ============================
        # STATISTICS
        # ============================

        st.header("Statistical Summary")

        st.dataframe(
            df.describe(
                include='all'
            )
        )

        # ============================
        # AUTO CHARTS
        # ============================

        st.header("Visualizations")

        numeric_cols = list(

            df.select_dtypes(
                include=[
                    "int64",
                    "float64"
                ]
            ).columns

        )

        if len(numeric_cols) > 0:

            for col in numeric_cols[:3]:

                fig = px.histogram(

                    df,

                    x=col,

                    title=f"Distribution of {col}"

                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        # ============================
        # AI SUMMARY
        # ============================

        st.header("AI Executive Summary")

        if st.button(
            "Generate AI Summary"
        ):

            with st.spinner(
                "Generating AI insights..."
            ):

                summary = generate_ai_summary(df)

            st.markdown(summary)

            create_pdf(summary)

            with open(
                "AI_Report.pdf",
                "rb"
            ) as pdf_file:

                st.download_button(

                    "Download PDF Report",

                    pdf_file,

                    file_name="AI_Report.pdf",

                    mime="application/pdf"

                )

        # ============================
        # ASK QUESTIONS
        # ============================

        st.header(
            "Ask Questions About Your Data"
        )

        user_question = st.text_input(
            "Enter your question"
        )

        if st.button(
            "Ask AI"
        ):

            if user_question:

                with st.spinner(
                    "Analyzing..."
                ):

                    answer = ask_question(
                        df,
                        user_question
                    )

                st.success(
                    "Answer Generated"
                )

                st.write(answer)

    except Exception as e:

        st.error(
            f"Error: {str(e)}"
        )