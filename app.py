from flask import Flask, render_template, request
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.window import Window
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# ---------------------------------------------------
# START SPARK SESSION (Spark Web UI: http://localhost:4040)
# ---------------------------------------------------a
spark = SparkSession.builder \
    .appName("ClickStreamAI") \
    .master("local[*]") \
    .config("spark.ui.enabled", "true") \
    .config("spark.ui.port", "4040") \
    .getOrCreate()

print("\n🔥 Spark Connected Successfully!")
print("🌐 Spark Web UI: http://localhost:4040")
print("🚀 Flask App: http://localhost:5000")
print("💡 Upload a CSV file and monitor Spark jobs in real-time!\n")

# ---------------------------------------------------
# HOME PAGE
# ---------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------------------------------------------
# ANALYZE CLICKSTREAM USING SPARK
# ---------------------------------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("file")
    company_name = request.form.get("company_name", "ShopX")

    if not file:
        return "❌ No file uploaded. Please upload a CSV file."

    filepath = "uploaded.csv"
    file.save(filepath)

    # Load CSV using Spark
    df = spark.read.csv(filepath, header=True, inferSchema=True)

    # Required columns check
    required = {"user_id", "page", "timestamp"}
    if not required.issubset(df.columns):
        return "❌ CSV must contain: user_id, page, timestamp"

    # Convert timestamp and get analysis date
    df = df.withColumn("timestamp", to_timestamp("timestamp"))
    
    # Get earliest date for report
    min_date = df.agg(min("timestamp")).collect()[0][0]
    analysis_date = min_date.strftime("%Y-%m-%d") if min_date else datetime.now().strftime("%Y-%m-%d")

    # Window for session creation
    w = Window.partitionBy("user_id").orderBy("timestamp")

    df = df.withColumn("prev_time", lag("timestamp").over(w))

    df = df.withColumn(
        "time_diff",
        (unix_timestamp("timestamp") - unix_timestamp("prev_time")) / 60
    )

    df = df.withColumn(
        "new_session",
        when((col("time_diff") > 30) | col("time_diff").isNull(), 1).otherwise(0)
    )

    df = df.withColumn(
        "session_id",
        sum("new_session").over(Window.partitionBy("user_id").orderBy("timestamp"))
    )

    # Calculate conversion funnel
    view_count = df.filter(col("page").contains("product") | col("page") == "home").count()
    cart_count = df.filter(col("page").contains("cart") | col("page").contains("add_to_cart")).count()
    checkout_count = df.filter(col("page").contains("checkout")).count()

    # Calculate rates
    view_to_cart_rate = (cart_count / view_count * 100) if view_count > 0 else 0
    cart_to_checkout_rate = (checkout_count / cart_count * 100) if cart_count > 0 else 0

    # Convert to Pandas for final stats
    pdf = df.toPandas()

    # Calculate metrics
    total_pageviews = len(pdf)
    unique_users = pdf["user_id"].nunique()
    total_sessions = pdf["session_id"].nunique()

    top_pages = pdf["page"].value_counts().head(5).to_dict()

    session_sizes = pdf.groupby("session_id").size()
    bounce_rate = (session_sizes[session_sizes == 1].count() / total_sessions) * 100 if total_sessions > 0 else 0

    results = {
        "total_events": total_pageviews,
        "unique_users": unique_users,
        "view_to_cart_rate": round(view_to_cart_rate, 2),
        "cart_to_checkout_rate": round(cart_to_checkout_rate, 2),
        "total_pageviews": total_pageviews,
        "total_sessions": total_sessions,
        "bounce_rate": round(bounce_rate, 2),
        "top_pages": top_pages,
        "company_name": company_name,
        "analysis_date": analysis_date,
        "funnel": {
            "view": view_count,
            "cart": cart_count,
            "checkout": checkout_count
        }
    }

    return render_template("index.html", results=results)


# ---------------------------------------------------
# SPARK UI REDIRECT PAGE
# ---------------------------------------------------
@app.route("/spark-ui")
def spark_ui():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Spark Web UI - ClickStream AI</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .btn { display: inline-block; padding: 12px 24px; background: #0066cc; color: white; text-decoration: none; border-radius: 5px; margin: 10px 5px; }
            .btn:hover { background: #0052a3; }
            .info-box { background: #e3f2fd; padding: 15px; border-radius: 5px; margin: 20px 0; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📊 Spark Web UI</h1>
            <div class="info-box">
                <h3>Monitor Spark Jobs in Real-Time</h3>
                <p>Access the Spark Web UI to see detailed information about your data processing jobs.</p>
            </div>
            
            <a href="http://localhost:4040" target="_blank" class="btn">🚀 Open Spark Web UI</a>
            <a href="/" class="btn">← Back to ClickStream AI</a>
            
            <h3>What you can monitor:</h3>
            <ul>
                <li><strong>Jobs</strong> - View all Spark processing jobs</li>
                <li><strong>Stages</strong> - See detailed execution steps</li>
                <li><strong>Storage</strong> - Check cached DataFrames</li>
                <li><strong>Environment</strong> - View Spark configuration</li>
                <li><strong>Executors</strong> - Monitor resource usage</li>
            </ul>
            
            <p><strong>Note:</strong> Spark Web UI will show data after you run an analysis.</p>
        </div>
    </body>
    </html>
    """


# ---------------------------------------------------
# RUN FLASK
# ---------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)