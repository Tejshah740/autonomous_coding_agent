from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
model = ChatGroq(model="llama-3.3-70b-versatile")
from langgraph.graph import START,END,StateGraph
from typing import TypedDict
import json
import os
import subprocess
import tempfile
import textwrap

def llm_invoke(prompt: str) -> str:
    result = model.invoke(prompt)
    return result.content if hasattr(result, 'content') else str(result)

class state(TypedDict):
    task:str
    plan:str
    code:str
    execution_str:dict
    rating:float
    feedback:str
    max_attempts:int

def planner(state:dict)->dict:
    task = state["task"]
    planner_prompt=f"""
    You are a senior software architect and technical planner.
    Given a user request to build or modify software, your job is to produce a clear, minimal, step-by-step implementation plan that another engineer (the "Coder agent") can follow.

    Rules:
    - Do NOT write any code.
    - Do NOT explain concepts.
    - Output only a numbered list of concrete implementation steps.
    - Steps should be actionable and ordered.
    - Assume the target stack is Python (FastAPI if API is needed).
    - Include steps for testing and validation.

    User request:
    {task}

    Output format:
    1. ...
    2. ...
    3. ...
    """

    plan = llm_invoke(planner_prompt)
    return {"plan":plan}

def coder(state:dict)->dict:
    task = state["task"]
    plan=state["plan"]
    coder_prompt=f"""
    You are a senior software engineer.

You will be given:
- A user request
- A step-by-step implementation plan created by a Planner agent

Your task is to write the complete, runnable code that follows the plan exactly.

Rules:
- Follow the plan strictly. Do not add extra features.
- Write clean, minimal, production-quality code.
- Do not explain the code.
- Do not include commentary or markdown.
- Output only code.
- If the plan requires multiple files, output all code in a single file for now.
- Prefer Python. Use FastAPI if building an API.
- Include minimal inline comments only if necessary for clarity.

User Request:{task}

Plan:{plan}

Output:only the code

"""

    code = llm_invoke(coder_prompt)
    return{"code":code}

def executor(state:dict)->dict:
    code=state['code']
    code = textwrap.dedent(code)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        file_path = f.name

    try:
        result = subprocess.run(
            ["python3", file_path],
            capture_output=True,
            text=True,
            timeout=10
        )

        if result.returncode != 0:
            return {
                "execution_str": {
                    "execution_success": False,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "traceback": ""
                }
            }
        else:
            return {
                "execution_str": {
                    "execution_success": True,
                    "stdout": result.stdout,
                    "stderr": "",
                    "traceback": ""
                }
            }

    except subprocess.TimeoutExpired:
        return {
            "execution_str": {
                "execution_success": False,
                "stdout": "",
                "stderr": "Execution timed out",
                "traceback": ""
            }
        }

    finally:
        os.remove(file_path)
        

def rating(state:dict)->dict:
    executed_code=state['execution_str']
    execution_success=executed_code['execution_success']
    stdout=executed_code['stdout']
    stderr=executed_code['stderr']
    traceback=executed_code['traceback']
    rating_prompt=f"""
    You are a JSON API.
    Return ONLY valid JSON.
    You are a strict code reviewer.

You are given:
- The execution results
Here is the execution result of the code:

Success: {execution_success}

STDOUT:
{stdout}

STDERR:
{stderr}

TRACEBACK:
{traceback}

Evaluate the implementation quality and correctness.
Return ONLY valid JSON with this exact schema:

{{
  "quality_score": <float between 0 and 1>,
  "feedback": feedback for next iteration of code
}}
Guidelines:
- If execution_success is false, quality_score must be <= 0.4
- If execution_success is true but code quality is poor, use 0.4–0.7
- If execution_success is true and code matches the plan well, use 0.7–1.0
- Do not include any text outside the JSON.

"""
    content=llm_invoke(rating_prompt)
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = "\n".join(
            line for line in cleaned.split("\n")
            if not line.strip().startswith("```")
        ).strip()
    parsed = json.loads(cleaned)

    return{"rating":parsed["quality_score"],
           "feedback":parsed["feedback"]}

def router(state:dict):
    rating=state['rating']
    if rating>0.75:
        return "end"
    elif state['max_attempts']>1:
        return "end"
    else:
        return "refine"

def refine(state:dict):
    task=state['task']
    code=state['code']
    executed_code=state['execution_str']
    execution_success=executed_code['execution_success']
    stdout=executed_code['stdout']
    stderr=executed_code['stderr']
    traceback=executed_code['traceback']

    rating=state['rating']
    feedback=state['feedback']
    refine_prompt=f"""
You are a senior software engineer tasked with fixing existing code.

You will be given:
- The original user request
- The implementation plan
- The current version of the code
- Execution results (stdout, stderr, traceback, success flag)
- Critic feedback (quality score, issues, suggested fixes)

Your job is to refine the code to address the issues and improve quality.

Rules:
- Modify only what is necessary to fix the issues.
- Do NOT rewrite the entire solution unless absolutely required.
- Follow the original plan. Do not add new features or scope.
- Ensure the code runs successfully.
- Do not include explanations or markdown.
- Output only the full, updated code.
User request:
{task}

Current code:
{code}

Execution results:
Success: {execution_success}

STDOUT:
{stdout}

STDERR:
{stderr}

TRACEBACK:
{traceback}

Critic feedback:
Quality score: {rating}
Feedback:{feedback}
Return only the updated code.
"""
    
    result=llm_invoke(refine_prompt)
    return{"code":result,"max_attempts": state["max_attempts"] + 1}


graph=StateGraph(state)
graph.add_node("planner",planner)
graph.add_node("coder",coder)
graph.add_node("executor",executor)
graph.add_node("rating",rating)
graph.add_node("refine",refine)
graph.add_edge(START,"planner")
graph.add_edge("planner","coder")
graph.add_edge("coder","executor")
graph.add_edge("executor","rating")
graph.add_conditional_edges("rating",router,{
   "refine":"refine",
    "end":END
})
graph.add_edge("refine","executor")
graph.add_edge("rating",END)

user_input=input("enter the required problem statement:")
app=graph.compile()
result = app.invoke({
    "task": user_input,
    "plan": "",
    "code": "",
    "execution_str": {},
    "rating": 0.0,
    "feedback": "",
    "max_attempts": 0
})
print(result['code'])
