package com.example.clickstream

import org.apache.spark.sql.{SparkSession, DataFrame, functions => F}
import org.apache.spark.sql.types.{StructType, StructField, StringType, TimestampType, IntegerType, DoubleType}
import org.apache.spark.sql.expressions.Window
import com.fasterxml.jackson.databind.ObjectMapper
import scala.util.Try

/**
 * A Spark/Scala application demonstrating the logic to process raw clickstream data
 * and generate the analysis JSON structure used by the frontend dashboard.
 *
 * This code requires a running Spark cluster environment.
 */
object ClickStreamAnalysis {

  // Define the schema for the incoming CSV data
  val clickstreamSchema = new StructType()
    .add(StructField("timestamp", TimestampType, true))
    .add(StructField("user_id", StringType, true))
    .add(StructField("session_id", StringType, true))
    .add(StructField("event_type", StringType, true)) // e.g., 'view', 'add_to_cart', 'checkout'
    .add(StructField("device_type", StringType, true)) // e.g., 'Android', 'iOS', 'Windows'
    .add(StructField("page_url", StringType, true)) // e.g., '/home', '/product/123', '/checkout'

  /**
   * Main function to run the analysis.
   * @param clickstreamDataPath The path to the input CSV file (e.g., "s3://data/clicks.csv").
   * @param siteName The name of the e-commerce site being analyzed.
   * @return A string containing the final JSON report.
   */
  def runAnalysis(clickstreamDataPath: String, siteName: String): String = {

    // 1. Initialize Spark Session
    implicit val spark: SparkSession = SparkSession.builder
      .appName(s"ClickStreamAnalysis - $siteName")
      .getOrCreate()

    import spark.implicits._

    // 2. Load and Prepare Data
    val rawDf = Try(spark.read
      .option("header", "true")
      .schema(clickstreamSchema)
      .csv(clickstreamDataPath))
      .getOrElse {
        spark.stop()
        throw new Exception(s"Failed to read data from $clickstreamDataPath")
      }

    // Clean up event_type for consistent funnel stages
    val df = rawDf.withColumn("event", F.lower(F.col("event_type")))
      .filter(F.col("event").isin("view", "add to cart", "checkout"))
      .cache()


    // --- 3. Compute Metrics ---

    val totalEvents = df.count()
    val uniqueUsers = df.select("user_id").distinct().count()

    // Conversion Funnel base counts
    val funnelDf = df.groupBy("event").count()

    val viewCount = funnelDf.filter($"event" === "view").select("count").as[Long].headOption.getOrElse(0L)
    val cartCount = funnelDf.filter($"event" === "add to cart").select("count").as[Long].headOption.getOrElse(0L)
    val checkoutCount = funnelDf.filter($"event" === "checkout").select("count").as[Long].headOption.getOrElse(0L)

    // Calculate conversion rates
    val viewToCartRate = if (viewCount > 0) (cartCount.toDouble / viewCount) * 100 else 0.0
    val cartToCheckoutRate = if (cartCount > 0) (checkoutCount.toDouble / cartCount) * 100 else 0.0

    // Report Date (using the max timestamp from the data for a realistic 'report_date')
    val reportDate = df.select(F.max("timestamp")).head().getTimestamp(0).toLocalDateTime.toLocalDate.toString


    // --- 4. Compute Distributions ---

    // Device Distribution
    val deviceDistDf = df.groupBy("device_type").count()
      .withColumn("percentage", F.round(F.col("count") * 100 / totalEvents, 2))
      .withColumnRenamed("device_type", "device")
      .select("device", "count", "percentage")
      .orderBy(F.desc("count"))

    // Popular Pages (using 'view' events for page interactions)
    val popularPagesDf = df.filter($"event" === "view")
      .groupBy("page_url").count()
      .withColumnRenamed("page_url", "page")
      .withColumnRenamed("count", "interactions")
      .orderBy(F.desc("interactions"))
      .limit(5)


    // --- 5. Assemble and Serialize Results ---

    val analysisResult = Map(
      "source" -> s"Spark/Scala Analysis of $siteName",
      "site_name" -> siteName,
      "report_date" -> reportDate,
      "metrics" -> Map(
        "total_events" -> totalEvents,
        "unique_users" -> uniqueUsers,
        "view_to_cart_rate_pct" -> viewToCartRate,
        "cart_to_checkout_rate_pct" -> cartToCheckoutRate
      ),
      "device_distribution" -> deviceDistDf.collect().map(row => Map(
        "device" -> row.getAs[String]("device"),
        "count" -> row.getAs[Long]("count"),
        "percentage" -> row.getAs[Double]("percentage")
      )),
      "conversion_funnel" -> Seq(
        Map("stage" -> "View", "count" -> viewCount),
        Map("stage" -> "Add to Cart", "count" -> cartCount),
        Map("stage" -> "Checkout", "count" -> checkoutCount)
      ),
      "popular_pages" -> popularPagesDf.collect().map(row => Map(
        "page" -> row.getAs[String]("page"),
        "interactions" -> row.getAs[Long]("interactions")
      ))
    )

    // Convert the Scala Map structure to a JSON string using Jackson
    val mapper = new ObjectMapper()
    val jsonReport = mapper.writerWithDefaultPrettyPrinter().writeValueAsString(analysisResult)

    // 6. Stop Spark and return the JSON
    spark.stop()
    jsonReport
  }

  // Example of how you would run this:
  def main(args: Array[String]): Unit = {
    // In a real environment, you would pass the file path and site name as arguments
    // For local testing, you would set up a mock file path here.
    // val resultJson = runAnalysis("/path/to/your/clickstream.csv", "MegaShop")
    // println(resultJson)
  }
}