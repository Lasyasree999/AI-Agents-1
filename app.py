import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from crewai import Agent, Task, Crew, Process, LLM

app = Flask(__name__, static_folder=".")
CORS(app)

# 1. Define your 5 distinct keys (Make sure to replace these with actual keys)
GROQ_KEY_1 = "your_groq_api_key_here" 
GROQ_KEY_2 = "your_groq_api_key_here"
GROQ_KEY_3 = "your_groq_api_key_here"
GROQ_KEY_4 = "your_groq_api_key_here"
GROQ_KEY_5 = "your_groq_api_key_here"

# 1. Define your separate LLMs with small token limits to avoid the 6000 TPM error
# We use max_tokens=50 for specialists so they don't use up the "bucket"
llm_soil = LLM(model="groq/llama-3.1-8b-instant", api_key=GROQ_KEY_1, max_tokens=50)
llm_weather = LLM(model="groq/llama-3.1-8b-instant", api_key=GROQ_KEY_2, max_tokens=50)
llm_crop = LLM(model="groq/llama-3.1-8b-instant", api_key=GROQ_KEY_3, max_tokens=50)

# Advisor and Translator need more tokens to write the final response
llm_advisor = LLM(model="groq/llama-3.1-8b-instant", api_key=GROQ_KEY_4, max_tokens=150)
llm_lang = LLM(model="groq/llama-3.1-8b-instant", api_key=GROQ_KEY_5, max_tokens=150)

# 2. Define Agents with very short backstories (Saves tokens!)
soil_agent = Agent(
    role="Soil Expert",
    goal="Give 1 sentence soil advice or N/A",
    backstory="Indian soil scientist.",
    llm=llm_soil, verbose=False, allow_delegation=False, max_iter=1
)
weather_agent = Agent(
    role="Weather Expert",
    goal="Give 1 sentence irrigation advice or N/A",
    backstory="Agri-meteorologist.",
    llm=llm_weather, verbose=False, allow_delegation=False, max_iter=1
)
crop_agent = Agent(
    role="Crop Expert",
    goal="Give 2 sentences pest advice or N/A",
    backstory="Senior Agronomist.",
    llm=llm_crop, verbose=False, allow_delegation=False, max_iter=1
)
advisor_agent = Agent(
    role="Advisor",
    goal="Summarize inputs into numbered steps with emojis.",
    backstory="Farming assistant.",
    llm=llm_advisor, verbose=False, allow_delegation=False, max_iter=1
)
lang_agent = Agent(
    role="Translator",
    goal="Translate advice to target language.",
    backstory="Agri-translator.",
    llm=llm_lang, verbose=False, allow_delegation=False, max_iter=1
)

def run_crew(query: str, language: str = "en") -> str:
    target = {"en": "English", "hi": "Hindi", "te": "Telugu"}.get(language, "English")

    t1 = Task(description=f"Query: {query}\nSoil advice or N/A", agent=soil_agent, expected_output="1 sentence or N/A.")
    t2 = Task(description=f"Query: {query}\nWeather advice or N/A", agent=weather_agent, expected_output="1 sentence or N/A.")
    t3 = Task(description=f"Query: {query}\nCrop advice or N/A", agent=crop_agent, expected_output="2 sentences or N/A.")
    
    t4 = Task(
        description=f"Combine inputs for '{query}' into steps with emojis.",
        agent=advisor_agent, expected_output="Summary in English.", context=[t1, t2, t3]
    )
    
    t5 = Task(
        description=f"Translate the advisor answer to {target}. Keep all emojis.",
        agent=lang_agent, expected_output=f"Final advice in {target}.", context=[t4]
    )

    my_crew = Crew(
        agents=[soil_agent, weather_agent, crop_agent, advisor_agent, lang_agent],
        tasks=[t1, t2, t3, t4, t5],
        process=Process.sequential,
        max_rpm=2, # Safety buffer for free tier
        verbose=True
    )

    return str(my_crew.kickoff())

# ── Routes ─────────────────────────────────────────────────────────────────────
CURRENT_MODEL = "llama-3.1-8b-instant"

@app.route("/")
def home():
    """Main dashboard page."""
    return render_template("index.html")

@app.route("/weather")
def weather():
    """Weather and irrigation advice page."""
    return render_template("weather.html")

@app.route("/schemes")
def schemes(): 
    """Government schemes page."""
    return render_template("schemes.html")

@app.route("/tips")
def tips():     
    """General farming tips page."""
    return render_template("tips.html")

@app.route("/api/ask", methods=["POST"])
def api_ask():
    """API endpoint for the AI Chatbot."""
    data = request.get_json()
    if not data or not data.get("query", "").strip():
        return jsonify({"error": "query required"}), 400
    
    query    = data["query"].strip()
    language = data.get("language", "en").strip().lower()
    
    # Validate language selection
    if language not in ("en", "hi", "te"):
        language = "en"
        
    try:
        # Calling the 5-agent CrewAI process
        return jsonify({
            "response": run_crew(query, language), 
            "model": CURRENT_MODEL
        })
    except Exception as e:
        print(f"ERROR IN API_ASK: {e}") 
        return jsonify({
            "error": str(e), 
            "response": f"⚠️ Agent error: {e}"
        }), 500

@app.route('/favicon.ico')
def favicon():
    return "", 204

if __name__ == "__main__":
    # Ensure your 5 keys are ready (using the separate LLM logic we discussed)
    print("\n" + "="*56)
    print(f"   SMART FARMING ASSISTANT  |  {CURRENT_MODEL} via Groq")
    print("="*56)
    print("   ✅ 5 Agents assigned to individual API Keys")
    print("   ✅ Routes active: /, /weather, /schemes, /tips")
    print("   ✅ http://localhost:5000")
    print("="*56+"\n")
    
    app.run(debug=True, host="0.0.0.0", port=5000)