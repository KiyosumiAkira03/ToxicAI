# ToxicAI
A text classification model specified on Vietnamese Toxicity Detection

# Setup
First install venv
```
python -m venv venv
venv\Scripts\activate
```

While in venv\ directory:
```
pip install -r requirements.txt
```

# Model
Create a \model folder directly in this repo
Then create 3 model folders named: `model_1` `model_2` `model_3`
Upload saved model files into those folders

# Usage
```
venv\Scripts\activate
python app.py
```
![](images/01.png)

# Note
The app only accepts .xlsx or .xls files for "Excel file:" and .txt file for "Keywords:".
The test file should have 2 columns: One for the sentences and one for the expected label.

The app will preprocess the data for certain abbrieviation or typos closest to terms listed in the .txt file first. If preprocessing is not needed, just upload a blank .txt file.
The first term of each block will be replaced for every version listed below it. Each block is separated with "endterm".

![](images/02.png)

The accuracy of preprocessing can be modified by changing "Fuzzy Threshold", the higher the stricter.

