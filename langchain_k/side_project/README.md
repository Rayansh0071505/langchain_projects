# Saturnin Research Assistant

A beautiful web-based chat interface for researching Saturnin using pitch deck, website content, and internet search.

## Features

- 🎨 Modern, clean UI with gradient design
- 💬 Real-time chat interface
- 🔍 Three research tools:
  - Pitch deck retrieval
  - Website content retrieval
  - Internet search (DuckDuckGo)
- 💾 Session memory for conversation context
- 📱 Responsive design

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   Create a `.env` file with:
   ```
   MISTRAL_API_KEY=your_mistral_key
   GROQ_API_KEY=your_groq_key
   ```

3. **Update PDF path in `app.py`:**
   ```python
   PDF_PATH = r"C:\Users\Amit\Downloads\Saturnin Pitch Deck_compressed.pdf"
   ```

## Running the App

### Option 1: FastAPI Web Interface (Recommended)

```bash
python app.py
```

Then open your browser to: **http://localhost:8080**

### Option 2: Console Interface

```bash
python main.py
```

## How It Works

### System Prompt + Tools
The agent uses **three tools**:
1. `pitchdeck_tool` - Retrieves info from the pitch deck
2. `website_tool` - Retrieves info from the website
3. `web_search` - Searches the internet

The **system prompt** tells the agent **WHEN** to use each tool:
- Questions about Saturnin → use pitch deck
- Questions about website → use website tool
- Questions about competitors/market → use web search

### Architecture

```
User Input → FastAPI → Agent → Tools → LLM → Clean Output → User
```

1. User sends message via web UI
2. FastAPI receives request
3. Agent processes with LangGraph checkpointer (memory)
4. Agent selects appropriate tool based on system prompt
5. Tool retrieves information
6. LLM generates response
7. Markdown cleaner removes formatting
8. Clean response sent back to user

## File Structure

```
side_project/
├── app.py              # FastAPI backend
├── main.py             # Console version
├── index.html          # Frontend UI
├── requirements.txt    # Dependencies
└── README.md          # This file
```

## API Endpoints

- `GET /` - Serves the frontend
- `POST /chat` - Chat endpoint
  - Request: `{"message": "your question", "session_id": "optional"}`
  - Response: `{"response": "answer", "session_id": "session_id"}`
- `GET /health` - Health check

## Troubleshooting

**Internet search not working?**
- Make sure the tool is named `"web_search"` (matches system prompt)

**Markdown not cleaned?**
- The `clean_markdown()` function removes `**`, `*`, headers, etc.

**Session not persisting?**
- Check that `session_id` is being sent with each request
