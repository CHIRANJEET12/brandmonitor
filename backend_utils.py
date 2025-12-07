import sqlite3
import ollama
import praw
import pandas as pd
from datetime import datetime
import streamlit as st

DB_NAME = "brand_monitor.db"
MODEL = "mistral:7b"


def init_db():
    """
    Initializes the database.
    Creates the 'mentions' table (including the 'brand' column)
    if it doesn't exist.
    """
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()

        cursor.execute("""
                CREATE TABLE IF NOT EXISTS mentions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                brand TEXT NOT NULL,  
                source TEXT NOT NULL,
                text TEXT NOT NULL,
                url TEXT,
                timestamp DATETIME,
                sentiment TEXT,
                topic TEXT,
                urgency TEXT
                       )
                """)
        

def add_mention(brand_name, source, text, url, timestamp):
    """Add a new mention with its brand"""
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM mentions WHERE url=?", (url,))
        if not cursor.fetchone():
            cursor.execute(
                "INSERT INTO mention(brand, source, text, url, timestamp) VALUES (?,?,?,?,?)",
                (brand_name,source,text,url,timestamp)
            )



def get_all_mentions_as_df(brand_name):
    """Fetches all mentions fro a specific brand"""
    with sqlite3.connect(DB_NAME) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM mention WHERE brand = ? ORDER BY timestamp DESC",
            conn,
            params=(brand_name)
        )
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    
def fetch_reddit_mention(brand_name, subreddit_list, client_id, client_secret):
    try:
        reddit = praw.Reddit(
            client_id = client_id,
            client_secret = client_secret,
            user_agent = "BrandMonitorApp v1.1 by /u/LocalUser",
            read_only = True
        )

        added_count = 0
        processed_urls = set()
        existing_df = get_all_mentions_as_df(brand_name)
        existing_urls = set(existing_df['url'].tolist())

        for sub_name in subreddit_list:
            try:
                subreddit = reddit.subreddit(sub_name)
                for post in subreddit.search(query=brand_name, sort="new", limit=20, time_filter="day"):
                    post_url = f"https://www.reddit.com{post.permalink}"
                    if post_url not in existing_urls and post_url not in processed_urls:
                        text_to_add = f"{post.title} {post.selftext}"
                        if add_mention(brand_name, "Reddit", text_to_add, post_url, datetime.fromtimestamp(post.created_utc)):
                            added_count += 1
                            processed_urls.add(post_url)
            except Exception as e:
                st.warning(f"Could not fetch from r/{sub_name}: {e}") 
        return added_count 
    
    except Exception as e:  
        if "401" in str(e):
            st.error(f"Reddit API Error: 401 Unauthorized. Please check your Client ID and Client Secret.")
        else:
            st.error(f"Reddit API Error: {e}")
        return 0


def get_sentiment(text):
    prompt_template = "Analyze the sentiment of the following text. Is it Positive , Negative or Neutral? Answer with only one word."

    full_prompt = f"{prompt_template} \n \n Text to Analyze: \n{text}"
    try:
        resp = ollama.generate(
            model=MODEL,
            prompt=full_prompt
        )
        return resp['response'].strip()
    except Exception as e:
        st.error(f"Ollama error (Sentiment): {e}")
        return None
    
def get_topic(text):
    """Classifies the text into topics using Ollama.generate."""
    prompt_template = """You are a text analysis engine. Your task is to read the following text and assign the **single best-fitting** category from the list below.
    **Categories & Definitions:**
    
    * **Customer Service Issue**: Problems with support, billing, shipping, or account interaction.
    * **Product Defect/Bug**: The product is broken, crashing, or not working as intended.
    * **High Price Complaint**: Feedback that the product or service is too expensive.
    * **Positive Review**: General praise, compliments, or success stories.
    * **Competitor Comparison**: The text explicitly mentions a competitor.
    * **Feature Request**: A suggestion for a new feature or an improvement to an existing one.
    * **PR/News**: Text that appears to be a press release, news article, or public announcement.
    * **Other**: Any other topic that does not clearly fit one of the categories above (e.g., general inquiry, spam, wrong email).
    
    **Rules:**
    1.  Choose only **one** category.
    2.  If none of the specific categories are a good match, you must use **'Other'**.
    3.  Output only the category name."""
    full_prompt = f"{prompt_template}\n\nText to analyze:\n{text}"
    try:
        resp = ollama.generate(
            model=MODEL,
            prompt=full_prompt
        )
        return resp['response'].strip()
    except Exception as e:
        st.error(f"Ollama error (Topic): {e}")
        return None
    

def get_urgency(text):
    """Determine the urgency of a text using ollama.generate."""

    prompt_template = """
    You are a PR crisis manager. Read this text. Is this a 'High Urgency' issue
    (e.g., safety risk, potential PR crisis, going viral) or a 'Low Urgency'
    issue (e.g., single user complaint, question)? Answer with 'High Urgency' or 'Low Urgency'.
    """
    full_prompt = f"{prompt_template}\n\nText to analyze:\n{text}"

    try:
        response = ollama.generate(
            model=MODEL,
            prompt=full_prompt
        )
        return response["response"].strip()
    except Exception as e:
        st.error(f"Ollama error (Urgency): {e}")
        return None
    
def update_mention_analysis(mention_id, sentiment, topic, urgency):
    """Updates a mention with its AI analysis."""
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("""UPDATE mentions
            SET sentiment = ?, topic = ?, urgency = ?
            WHERE id = ?
            """,
            (sentiment, topic, urgency, mention_id))
        conn.commit()

def generate_positive_report_summary(df):
    """Generates a detailed, high-level summary of POSITIVE feedback."""
    positive_texts = "\n---\n".join(df[df['sentiment'] == 'positive']['text'].tolist())
    if not positive_texts:
        return "No positive feedback found to summarize."
    
    positive_texts_subset = positive_texts[:4000]
    full_prompt = f"""
    You are an expert customer experience analyst.
    Your task is to analyze the following POSITIVE customer feedback and identify the main strengths appreciated by customers.

    Please provide a concise, business-oriented summary in exactly 3 bullet points covering:
    1. The top recurring points or aspects customers praised.
    2. The underlying strengths or reasons behind this positive sentiment (e.g., product quality, service experience, brand trust, etc.).
    3. The potential opportunities for the brand to further capitalize on these strengths.

    Be objective, avoid repetition, and use short, impactful sentences.

    POSITIVE CUSTOMER FEEDBACK:
    {positive_texts_subset}
    """

    try:
        response = ollama.generate(
            model=MODEL,
            prompt=full_prompt
        )
        return response["response"].strip()
    except Exception as e:
        st.error(f"Ollama error (Positive Summary): {e}")
        return "Error generating summary."
    

def generate_negative_report_summary(df):
    """Generates a detailed, high-level summary of NEGATIVE feedback."""
    negative_texts = "\n---\n".join(df[df['sentiment'] == 'Negative']['text'].tolist())
    if not negative_texts:
        return "No negative feedback found to summarize."

    negative_texts_subset = negative_texts[:4000]
    full_prompt = f"""
    You are an expert customer experience analyst.
    Your task is to analyze the following NEGATIVE customer feedback and identify the most common pain points.

    Please provide a concise, business-oriented summary in exactly 3 bullet points covering:
    1. The top recurring complaints or issues customers mentioned.
    2. The underlying cause or pattern behind these issues (if visible).
    3. The potential impact or area of improvement for the brand.

    Be objective, avoid repetition, and use short, impactful sentences.

    NEGATIVE CUSTOMER FEEDBACK:
    {negative_texts_subset}
    """

    try:
        response = ollama.generate(
            model=MODEL,
            prompt=full_prompt
        )
        return response["response"].strip()
    except Exception as e:
        st.error(f"Ollama error (Negative Summary): {e}")
        return "Error generating summary."




def generate_report_summary(df):
    """Generates a high-level summary of NEGATIVE feedback using ollama.generate."""
    negative_texts = "\n---\n".join(df[df['sentiment'] == 'Negative']['text'].tolist())
    if not negative_texts:
        return "No negative feedback found to summarize."

    negative_texts_subset = negative_texts[:4000]

    full_prompt = f"""
        You are a product strategist. Read the following customer suggestions and feature requests.
        Analyze the underlying needs and ideas.

        Based *only* on these comments, provide a bullet-point summary of:
        1.  **Top Suggestions:** What are the most common or impactful ideas users are asking for?
        2.  **Future Opportunities:** What new features or future directions should the company consider working on based on these suggestions?

        Group similar ideas together.

        CUSTOMER SUGGESTIONS:
        {negative_texts_subset}
        """

    try:
        response = ollama.generate(
            model=MODEL,
            prompt=full_prompt
        )
        return response["response"].strip()
    except Exception as e:
        st.error(f"Ollama error (Negative Summary): {e}")
        return "Error generating summary."


