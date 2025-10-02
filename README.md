# Foreign Trade Time Series Forecaster (Comex-Forecaster)
A user-friendly desktop application built with Python for performing time series analysis and forecasting on Brazilian foreign trade data (Comex Stat). This tool automates the entire workflow from data consolidation to model fitting and prediction, providing valuable insights into trade trends.

## 📜 Overview
This application empowers users to analyze vast amounts of import/export data by:

Consolidating raw monthly CSV files.

Filtering data based on user-defined parameters (products, states, and trade partners).

Automatically fitting the best SARIMA (Seasonal AutoRegressive Integrated Moving Average) time series models.

Generating and exporting 24-month forecasts for both trade value (FOB) and volume (net weight).

The entire process is managed through an intuitive graphical user interface (GUI) designed for accessibility, regardless of the user's technical background.

## ✨ Key Features
Multilingual Interface: Full support for English, Portuguese, and Spanish. The entire UI and log output dynamically translates.

Flexible Data Filtering: Users can specify which NCMs (Nomenclatura Comum do Mercosul - product codes) and States (UFs) to include in the analysis.

Configurable Analysis Scope: Choose between two modes for selecting trade partners:

Pareto Analysis: Automatically identifies the top countries that constitute a user-defined percentage (e.g., 80%) of the total trade value.

All Countries: Performs an exhaustive analysis including every trade partner in the dataset (performance-intensive).

Automated SARIMA Modeling: Leverages pmdarima's auto_arima to find the optimal parameters and fit robust seasonal models for each individual time series.

Real-Time Logging: A detailed log panel provides step-by-step descriptions of the process, showing what is happening and why it's important.

Organized CSV Output: Forecasts are automatically saved into a structured directory, sorted by trade flow (import/export), NCM, state, and country.

## ⚙️ How It Works
The application follows a robust data processing pipeline:

Data Consolidation: Reads all raw CSV files from the specified import and export folders into two main DataFrames.

Filtering & Scope: Narrows down the dataset based on the user-defined NCMs, states, and the chosen country selection method (Pareto or All).

Time Series Preparation: Transforms the filtered tabular data into hundreds or thousands of individual monthly time series.

Parallel Model Fitting: Fits a unique SARIMA model to each time series in parallel to maximize processing speed.

Forecasting: Uses the fitted models to predict the next 24 months for each series.

Export: Saves each forecast as a separate CSV file in a structured output directory.

## 🚀 Getting Started
Prerequisites
You need Python 3 installed on your system. The required libraries can be installed via pip:


~~~ Bash

pip install pandas pmdarima statsmodels joblib numpy==1.26.4
~~~

Usage
Download the Data: Get the raw CSV data from the official Brazilian government portal: Comex Stat - Raw Database.

Organize Files: Create two folders, one for export CSVs (e.g., my_data/exports) and one for import CSVs (e.g., my_data/imports). Place the downloaded files accordingly.

Run the Application: Execute the script from your terminal:


~~~Bash

python your_script_name.py
~~~

Configure and Run:

Use the GUI to select your export, import, and output folders.

Enter the desired NCMs and states (or leave states blank for all).

Choose your country selection method.

Click "Start Analysis".

## 📦 Creating a Standalone Executable (.exe)
You can package this application into a single executable file for Windows using PyInstaller.

Install PyInstaller:

~~~Bash

pip install pyinstaller
~~~
Run the Command: Navigate to the script's directory in your terminal and run:

~~~Bash

pyinstaller --onefile --windowed your_script_name.py

~~~
--onefile: Bundles everything into a single .exe file.

--windowed: Prevents the command prompt from appearing when you run the application.

The executable will be located in the dist folder.

## 📄 License
This project is licensed under the MIT License. See the LICENSE file for details.