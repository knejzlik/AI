using System;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace BikeSharingPrediction
{
    public class BikeData
    {
        [LoadColumn(2)] public float Season;
        [LoadColumn(3)] public float Year;
        [LoadColumn(4)] public float Month;
        [LoadColumn(5)] public float Hour;
        [LoadColumn(6)] public float Holiday;
        [LoadColumn(7)] public float Weekday;
        [LoadColumn(8)] public float WorkingDay;
        [LoadColumn(9)] public float WeatherSit;
        [LoadColumn(10)] public float Temp;
        [LoadColumn(11)] public float ATemp;
        [LoadColumn(12)] public float Humidity;
        [LoadColumn(13)] public float Windspeed;
        [LoadColumn(16)] public float Count; // Label
    }

    public class BikePrediction
    {
        [ColumnName("Score")]
        public float PredictedCount;
    }

    class Program
    {
        static void Main(string[] args)
        {
            var mlContext = new MLContext(seed: 0);
            string dataPath = "hour.csv";

            // Load Data
            IDataView dataView = mlContext.Data.LoadFromTextFile<BikeData>(
                dataPath,
                hasHeader: true,
                separatorChar: ',');

            // Split Data
            var split = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.3);

            // Create Pipeline
            var pipeline = mlContext.Transforms.CopyColumns("Label", "Count")
                .Append(mlContext.Transforms.Concatenate("Features",
                    "Season", "Year", "Month", "Hour", "Holiday", "Weekday",
                    "WorkingDay", "WeatherSit", "Temp", "ATemp", "Humidity", "Windspeed"))
                .Append(mlContext.Regression.Trainers.Sdca());

            // Train Model
            Console.WriteLine("Training model...");
            var model = pipeline.Fit(split.TrainSet);

            // Evaluate Model
            Console.WriteLine("Evaluating model...");
            var predictions = model.Transform(split.TestSet);
            var metrics = mlContext.Regression.Evaluate(predictions, labelColumnName: "Label");

            Console.WriteLine("Prumerna absolutni chyba (MAE): " + metrics.MeanAbsoluteError);
            Console.WriteLine("Prumerna kvadraticka chyba (MSE): " + metrics.MeanSquaredError);
        }
    }
}
