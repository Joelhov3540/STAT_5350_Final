# Airbnb Review Sentiment Analysis App

This Streamlit application performs sentiment analysis on Airbnb reviews using OpenAI's LLMs. It classifies reviews as Positive (1), Neutral (0), or Negative (-1).

## Setup from Scratch

1.  **Clone the repository** (if you haven't already):
    ```bash
    git clone <repository-url>
    cd 5350final
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r code/requirements.txt
    ```

3.  **API Key Configuration**:
    *   **Option A**: Create a `.env` file in the root directory and add your key:
        ```
        OPENAI_API_KEY=sk-...
        ```
    *   **Option B**: Enter your API key directly in the application sidebar.

## Running the App

Run the Streamlit app from the root directory:

```bash
streamlit run code/app.py
```

The app will open in your default browser at `http://localhost:8501`.

## Features
*   **Single Review Analysis**: Enter a review manually to get instant sentiment feedback.
*   **Batch Analysis**: Upload a CSV file (must contain a `comments` column) to process multiple reviews at once.
*   **Cost Tracking**: estimates the API cost for your usage.
*   **Export**: Download the analyzed results as a CSV.

## Reflection

**Q: What changes were required to adapt your Kiro + OpenAI sentiment pipeline from a notebook environment to a Streamlit application, and what challenges did you encounter in handling user input, state, or API calls interactively?**

**A:**

Adapting the notebook to a Streamlit app required several architectural changes:

1.  **Modularization**: The monolithic notebook code had to be broken down. I refactored the classes (`Config`, `PromptEngine`, `OpenAIClient`, etc.) into a separate module (`sentiment_analysis.py`) to keep the UI logic (`app.py`) clean and separation of concerns intact.
2.  **State Management**: In a notebook, variables persist between cells. In Streamlit, the entire script reruns on every interaction. I had to ensure that expensive objects (like the `OpenAIClient`) were re-initialized correctly or efficient enough to be recreated. Streamlit's session state could be used for more complex persistence, but for this simple app, re-instantiating the config on each run was sufficient given the lightweight nature of the classes.
3.  **User Input Handling**: Notebooks typically hardcode file paths or use `input()`. Streamlit requires specific widgets (`st.text_input`, `st.file_uploader`). Adapting the `ReviewDataLoader` to handle the file-like object returned by `st.file_uploader` instead of just a file path string was a key change.
4.  **Interactive Feedback**: In a notebook, you print progress to stdout. In Streamlit, I had to replace `print` statements with `st.spinner`, `st.progress`, and `st.metric` to provide visual feedback to the user during long-running batch operations.
5.  **Error Handling**: Exception handling had to be more robust to prevent the app from crashing and displaying raw stack traces to the user. I added `try-except` blocks around configuration and data loading steps to show user-friendly `st.error` messages.
