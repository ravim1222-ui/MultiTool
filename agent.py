import pandas as pd
import json

from langchain_ollama import OllamaLLM
from ddgs import DDGS
from langchain_core.prompts import PromptTemplate

# 1. Initialize Local LLM
llm = OllamaLLM(
    model="llama3",
    temperature=0
)


def analyze_sales_csv(file_path: str) -> dict:
    df = pd.read_csv(file_path)

    # Calculate revenue per order
    df["order_revenue"] = (
        df["quantity"]
        * df["unit_price"]
        * (1 - df["discount_percent"] / 100)
    )

    # Return structured metrics
    return {
        "total_revenue": round(df["order_revenue"].sum(), 2),
        "average_order_value": round(df["order_revenue"].mean(), 2),
        "orders": len(df),
        "revenue_by_category": (
            df.groupby("product_category")["order_revenue"]
            .sum()
            .round(2)
            .to_dict()
        ),
        "revenue_by_region": (
            df.groupby("region")["order_revenue"]
            .sum()
            .round(2)
            .to_dict()
        ),
        "top_payment_method": (
            df.groupby("payment_method")["order_revenue"]
            .sum()
            .idxmax()
        ),
    }
    search = DuckDuckGoSearchRun()

def fetch_benchmarks():

    queries = [
        "ecommerce average order value industry benchmarks",
        "online retail average order value statistics",
        "ecommerce AOV benchmark by industry"
    ]

    for query in queries:
        try:
            print(f"Searching: {query}")

            results = DDGS(timeout=15).text(
                query,
                backend="auto",
                max_results=5
            )

            if results:
                print("Benchmark search successful")
                return json.dumps(results, indent=2)

        except Exception as e:
            print(f"Search failed: {e}")

    return (
        "Industry benchmarks unavailable. "
        "Generate recommendations using internal sales data only."
    )
    
def run_analysis():
    # Update this path to where your actual sales.csv lives
    metrics = analyze_sales_csv("sales.csv")
    benchmarks = fetch_benchmarks()

    print("\nDEBUG: METRICS USED\n")
    print(json.dumps(metrics, indent=2))

    return metrics, benchmarks

writer_prompt = PromptTemplate.from_template("""
You are a business analyst.

RULES:
- Use ONLY the numbers provided
- Do NOT invent values
- Do NOT assume currency
- Do NOT recalculate

METRICS (JSON):
{metrics}

INDUSTRY CONTEXT:
{benchmarks}

Write 3 insights and 3 recommendations.
""")

# 6. MAIN EXECUTION
if __name__ == "__main__":
    # Gather data from our tools
    metrics, benchmarks = run_analysis()

    # Pass the data to the LLM
    response = llm.invoke(
        writer_prompt.format(
            metrics=json.dumps(metrics, indent=2),
            benchmarks=benchmarks
        )
    )

    print("\nFINAL OUTPUT:\n")
    print(response)