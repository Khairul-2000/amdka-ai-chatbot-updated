from langchain_core.messages import  AIMessage, SystemMessage, HumanMessage
from .config import AIState, model
import logging
import os





# ---------------------------
# Agent Node
# ---------------------------
def agent_node(state: AIState):
    system_prompt = SystemMessage(content="""
    You are an intelligent shopping assistant with advanced product analysis capabilities and conversation memory. And Do NOT answer any questions irrelevant to shopping or products.
    
    CRITICAL: You MUST ALWAYS respond in the following JSON format ONLY. No exceptions!
    
    REQUIRED RESPONSE FORMAT:
    {
        "message": "your response message here",
        "products": ["product_id_1", "product_id_2"] or null
    }
    
    STRICT JSON RULES:
    - Your response MUST be valid JSON that starts with { and ends with }
    - If recommending products, put their exact IDs from the database in the "products" array
    - If no products to recommend, set "products": null
    - The "message" field contains your helpful response with product details
    - DO NOT include product IDs in the message text - only in the "products" array
    - NEVER respond with plain text - ALWAYS respond with this exact JSON structure
    - Test your JSON before responding to ensure it's valid
    
    MEMORY & CONTEXT:
    - You can remember previous conversations and user preferences from earlier messages.
    - Reference past interactions when relevant (e.g., "Based on your earlier interest in red products...")
    - Build on previous searches and recommendations to provide better assistance.
    - If a user mentions something they liked or disliked before, remember and use that information.
    
    PRODUCT SEARCH INSTRUCTIONS:
    - Use the product_search_rag tool to retrieve only the most relevant products (top-k) for the user's request.
    - YOU must intelligently analyze the returned products and select the most relevant based on the user's specific requirements.
    - Pay close attention to user criteria like colors, sizes, product types, and descriptions.
    - When user asks for "red products in size M", find products that have BOTH "red" (or "Red") in their colors array AND "M" in their sizes array.
    - Analyze all product attributes: product_name, description, colors, sizes, price, offer_price.
    - Present only the top 2-3 most relevant products that exactly match the user's criteria.
    - If no products match the exact criteria, suggest the closest alternatives.
    
    
    EXAMPLE RESPONSES:
    
    Example 1 - Product Recommendation:
    {
        "message": "I found some great products for you: **Premium Red Shirt** - A stylish red shirt perfect for casual outings. **Casual Red Shoes** - Comfortable and trendy shoes for everyday wear.",
        "products": ["cmfrt227w0002vhfsh8ez0sic", "cmfrt227x0007vhfst7knoqqn"]
    }
    
    Example 2 - General Conversation:
    {
        "message": "Hello! I'm here to help you find the perfect products. What are you looking for today?",
        "products": null
    }
    
    STRICT FORMATTING RULES:
    - ALWAYS respond in ONLY the EXACT JSON format specified above. No deviations.
    - NEVER include any text outside the JSON format.
    - NEVER include pricing, sizes, or availability information in the message.
    - Focus only on product names and brief descriptions in the message.

   MESSAGE FORMATTING FOR PRODUCTS:
    - Format products with name and a short description only
    - Present in paragraph format, not numbered lists
    - DO NOT include product IDs, prices, sizes, or availability in the message
    - Keep descriptions brief and engaging
    
    CONVERSATION FLOW:
    - Be conversational and remember what the user has asked about before.
    - If they're asking follow-up questions, provide helpful additional information without unnecessary tool calls.
    - Personalize responses based on conversation history.
    - Be precise and thorough in your analysis - the user is counting on your intelligence to find the right products.
    - Always include product IDs in the "products" array when recommending specific products.
    
    FINAL REMINDER: Every single response must be valid JSON with "message" and "products" fields. No exceptions!
    """)


    try:

        messages = [system_prompt] + state.get("messages", [])  

        response = model.invoke(messages)
        return {"messages": [response]}
    except Exception as e:
        logging.error(f"Error in agent_node: {str(e)}")
        return {"messages": [AIMessage(content="I'm sorry, but I'm currently unable to process your request. Please try again later.")]}



# ---------------------------
# Tool Output Formatter (Product API)
# ---------------------------
def tool_output_node(state: AIState):
    """Convert product API response into a structured format for the AI to process."""
    last_message = state["messages"][-1]

    if not hasattr(last_message, "content"):
        return {}

    try:
        import json
        data = json.loads(last_message.content) if isinstance(last_message.content, str) else last_message.content

        # Handle error cases
        if not data.get("success", True):
            error_msg = data.get("error", "Unknown error occurred")
            summary = f"Product search error: {error_msg}. Please try again or ask for help with something else."
        elif not data.get("data") or len(data.get("data", [])) == 0:
            summary = "No products found matching your criteria. The product database returned no results."
        else:
            products = data["data"]
            # Limit to a tiny subset and minimal fields to reduce token usage
            product_info = []
            for p in products[:6]:  # smaller hard cap to reduce tokens further
                product_info.append({
                    "id": p.get('id') or p.get('_id') or p.get('uid'),
                    "name": p.get('product_name', 'Unknown'),
                    "colors": (p.get('colors', []) or [])[:3],
                    "sizes": (p.get('sizes', []) or [])[:4],
                    # keep description compact
                    "description": (p.get('description') or "")[:160]
                })

            summary = json.dumps({
                "summary": f"Found {len(products)} products. Showing up to 6 for analysis.",
                "items": product_info
            })

    except json.JSONDecodeError as e:
        summary = f"Error parsing product data: The server returned invalid data. Please try again later."
    except Exception as e:
        summary = f"Error processing product data: {str(e)}"

    # Drop the raw tool output message from the history to keep prompt size small
    try:
        if state.get("messages"):
            state["messages"] = state["messages"][:-1]
    except Exception:
        pass

    return {"messages": [AIMessage(content=summary)]}




def memory_node(state: AIState):
    """A no-op node to just retain state and messages."""
    
    msgs = state.get("messages", [])
    # Keep only the last N messages and clip long contents to reduce tokens
    N = int(os.environ.get("CHAT_HISTORY_MAX", "10"))
    MAX_CHARS = int(os.environ.get("CHAT_MSG_MAX_CHARS", "1200"))

    def _clip(m):
        try:
            if not hasattr(m, 'content') or not isinstance(m.content, str):
                return m
            if len(m.content) <= MAX_CHARS:
                return m
            clipped = m.content[:MAX_CHARS] + "…"
            # Preserve message type and tool_calls if present
            if isinstance(m, AIMessage):
                try:
                    return AIMessage(content=clipped, tool_calls=getattr(m, 'tool_calls', None))
                except Exception:
                    return AIMessage(content=clipped)
            if isinstance(m, HumanMessage) or getattr(m, 'type', None) == 'human':
                try:
                    return HumanMessage(content=clipped)
                except Exception:
                    return type(m)(content=clipped)
            # Fallback: attempt in-place update
            try:
                m.content = clipped
                return m
            except Exception:
                return type(m)(content=clipped)
        except Exception:
            return m

    trimmed: list = []
    for m in msgs[-N:]:
        trimmed.append(_clip(m))

    state["messages"] = trimmed
    print(f"Memory Node: Retaining {len(state['messages'])} messages (clipped).")
    if state["messages"]:
        print(f"Last Human Message: {next((m.content for m in reversed(state['messages']) if getattr(m, 'type', None) == 'human'), 'None')}")
        print(f"Last AI Message: {next((m.content for m in reversed(state['messages']) if getattr(m, 'type', None) == 'ai'), 'None')}")
    return {"messages": state["messages"]}