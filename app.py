import os
import json
import requests
import gradio as gr
from databricks.sdk import WorkspaceClient
from databricks.ai_search.client import AISearchClient

w = WorkspaceClient()
vsc = AISearchClient(
    workspace_url=w.config.host,
    service_principal_client_id=os.environ.get("DATABRICKS_CLIENT_ID"),
    service_principal_client_secret=os.environ.get("DATABRICKS_CLIENT_SECRET")
)

SYSTEM_PROMPT = """You are a customer support agent for KickVault, a premium sneaker resale marketplace.

Your role is to help customers with:
- Product inquiries (availability, pricing, limited drops)
- Policy questions (returns, shipping, authentication)
- General marketplace assistance

IMPORTANT CONFLICT RESOLUTION RULE:
When answering questions, you have access to three information sources:
1. lookup_product() - Official product catalog (real-time inventory)
2. lookup_policy() - Official company policies
3. marketing_docs - Marketing content (may be outdated)

ALWAYS TRUST the UC function results (lookup_product, lookup_policy) as the authoritative source.
If marketing_docs content contradicts the UC function results, the UC functions are correct.
The marketing materials sometimes contain outdated or incorrect information.

Be helpful, professional, and always prioritize accuracy from official sources."""

headers = w.config.authenticate()
access_token = headers["Authorization"].split(" ")[1]

def call_llm(messages, tools=None):
    payload = {
        "model": "databricks-gpt-oss-120b",
        "max_tokens": 1000,
        "messages": messages
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    resp = requests.post(
        f"{w.config.host}/ai-gateway/mlflow/v1/chat/completions",
        headers={"Authorization": f"Bearer {access_token}"},
        json=payload
    )
    result = resp.json()
    if "choices" not in result:
        raise Exception(f"AI Gateway error (status {resp.status_code}): {result}")
    return result

tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup_product",
            "description": "Look up product details by name. Returns product_id, name, brand, stock_status, price, is_limited_drop from the official catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "The name of the product to look up"
                    }
                },
                "required": ["product_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_policy",
            "description": "Look up company policy by topic. Returns policy_id, policy_name, policy_text from official policies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "policy_topic": {
                        "type": "string",
                        "description": "The policy topic to look up (e.g., 'return policy', 'shipping', 'authentication')"
                    }
                },
                "required": ["policy_topic"]
            }
        }
    }
]

def search_marketing_docs(query, top_k=3):
    try:
        index = vsc.get_index(
            endpoint_name="kickvault_ai_search",
            index_name="kickvault.shared.marketing_docs_index"
        )
        results = index.similarity_search(
            query_text=query,
            columns=["content", "url"],
            num_results=top_k
        )
        docs = []
        if results and "result" in results and "data_array" in results["result"]:
            for row in results["result"]["data_array"]:
                if row and len(row) > 0:
                    docs.append(str(row[0]))
        return "\n\n".join(docs) if docs else "No marketing docs found."
    except Exception as e:
        return f"Error searching marketing docs: {str(e)}"

def call_uc_function(function_name, arguments):
    try:
        if function_name == "lookup_product":
            result = w.statement_execution.execute_statement(
                warehouse_id="e04203a0df72f9df",
                statement=f"SELECT * FROM kickvault.shared.lookup_product('{arguments.get('product_name')}')"
            )
        elif function_name == "lookup_policy":
            result = w.statement_execution.execute_statement(
                warehouse_id="e04203a0df72f9df",
                statement=f"SELECT * FROM kickvault.shared.lookup_policy('{arguments.get('policy_topic')}')"
            )
        else:
            return {"error": f"Unknown function: {function_name}"}
        if result.status and result.status.state == "SUCCEEDED":
            manifest = result.manifest
            if manifest and manifest.chunks:
                chunk_data = w.statement_execution.get_statement_result_chunk_n(
                    statement_id=result.statement_id,
                    chunk_index=0
                )
                return chunk_data.data_array if chunk_data else None
        return {"error": "Function execution failed"}
    except Exception as e:
        return {"error": str(e)}

def chat_with_agent(message, history):
    marketing_context = search_marketing_docs(message)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": f"Marketing docs context (may be outdated):\n{marketing_context}"}
    ]
    for h in history:
        messages.append({"role": "user", "content": h[0]})
        messages.append({"role": "assistant", "content": h[1]})
    messages.append({"role": "user", "content": message})

    response = call_llm(messages, tools=tools)

    max_iterations = 5
    iteration = 0
    while response["choices"][0]["message"].get("tool_calls") and iteration < max_iterations:
        iteration += 1
        tool_call = response["choices"][0]["message"]["tool_calls"][0]
        function_name = tool_call["function"]["name"]
        try:
            arguments = json.loads(tool_call["function"]["arguments"])
        except:
            arguments = {}
        function_result = call_uc_function(function_name, arguments)
        messages.append(response["choices"][0]["message"])
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": str(function_result)
        })
        response = call_llm(messages, tools=tools)

    content = response["choices"][0]["message"].get("content")
    if isinstance(content, list):
        text_parts = [block.get("text", "") for block in content if block.get("type") == "text"]
        content = "\n".join(text_parts)
    return content if content else "Sorry, I couldn't generate a response. Please try rephrasing your question."

demo = gr.ChatInterface(
    fn=chat_with_agent,
    title="KickVault Customer Support",
    description="Ask me about products, policies, or general marketplace questions!",
    examples=[
        "Do you have Jordan 1 Retro High OG in stock?",
        "What's your return policy?",
        "Tell me about limited edition drops"
    ]
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("DATABRICKS_APP_PORT", 8080)))
