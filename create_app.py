from flask import Flask, render_template, request
import numpy as np
import pandas as pd
from convex_optimisation import solvent_optimisation

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/result', methods=['POST'])
def result():
    filename = request.form['filename']
    # Assuming the inputs for the arrays are comma-separated strings
    target = np.fromstring(request.form['target'], sep=',')
    tolerance = np.fromstring(request.form['tolerance'], sep=',')
    no_of_solvents = int(request.form['no_of_solvents'])

    result_df = solvent_optimisation(filename, target, tolerance, no_of_solvents)

    return render_template('result.html', result=result_df.to_html())

if __name__ == '__main__':
    app.run(debug=True)


