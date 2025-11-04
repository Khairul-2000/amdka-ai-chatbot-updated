from langchain_core.messages import  HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.mongodb import MongoDBSaver

from .config import AIState, tools
from .Nodes import agent_node, tool_output_node, memory_node
import os
from dotenv import load_dotenv
import re
import os, getpass


def _set_env(var: str):
    # Check if the variable is set in the OS environment
    env_value = os.environ.get(var)
    if not env_value:
        # If not set, prompt the user for input
        env_value = getpass.getpass(f"{var}: ")

    # Set the environment variable for the current process
    os.environ[var] = env_value

_set_env("LANGSMITH_API_KEY")
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "langchain-academy"



load_dotenv()


# ---------------------------
# Build Graph
# ---------------------------
graph = StateGraph(AIState)

graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode(tools))
graph.add_node("memory", memory_node)


graph.add_node("tool_output", tool_output_node)

graph.add_conditional_edges(
    "agent",
    lambda state: "tools" if state["messages"][-1].tool_calls else END,
    {"tools": "tools", END: END}
)

graph.add_edge("tools", "tool_output")
graph.add_edge("tool_output", "agent")
graph.add_edge("memory", "agent")

graph.set_entry_point("memory")








def main(thread_id: str, user_input: str):
    

    with MongoDBSaver.from_conn_string(os.getenv("MONGO_URI")) as checkpointer:
        # checkpointer.setup()

    
        # Compile app with the checkpointer
        app = graph.compile(checkpointer=checkpointer)

        

        
        with open("thread_id.txt", "w") as f:
            f.write(thread_id)
        config = {"configurable": {"thread_id":thread_id}}
            
        print(f"🧠 Testing with Memory (Session: {thread_id[:8]})")
        print("="*60)

                # First message
        messages = [HumanMessage(content=user_input)]
            
        print("-------------------Debug Info-------------------")
        print(f"Thread ID: {thread_id}",end="\n")
        print(f"User Input: {user_input}",end="\n")
        print(f"Config: {config}",end="\n")
        print(f"Messages: {messages}",end="\n")
        print("------------------------------------------------")

        result = app.invoke({"messages":messages}, config=config)

        print("🤖 Bot Response (JSON):")
        # Prefer the final agent JSON that matches our required schema
        final_json = None
        fallback_text = None
        for msg in reversed(result.get("messages", [])):
            if not hasattr(msg, 'content'):
                continue
            if type(msg).__name__ != 'AIMessage':
                continue
            content = msg.content or ""
            # Strip code-fence if present
            try:
                if content.strip().startswith("```json"):
                    match = re.search(r"```json(.*?)```", content, re.DOTALL)
                    if match:
                        content = match.group(1).strip()
                import json
                parsed = json.loads(content)
                # Look for the required schema from the agent
                if isinstance(parsed, dict) and "message" in parsed and "products" in parsed:
                    final_json = parsed
                    break
                # Keep the most recent AI text as a fallback
                fallback_text = content
            except Exception:
                fallback_text = content

        import json as _json
        if final_json is not None:
            print(_json.dumps(final_json, indent=2))
            return _json.dumps(final_json)

        # If no valid agent JSON found, wrap fallback text into required schema
        safe_message = fallback_text if isinstance(fallback_text, str) and fallback_text else "I'm here to help. Please try again."
        wrapped = {"message": safe_message, "products": None}
        print(_json.dumps(wrapped, indent=2))
        return _json.dumps(wrapped)

     
           
