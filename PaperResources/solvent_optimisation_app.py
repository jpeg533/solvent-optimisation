
import sys
from PyQt6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QPushButton, QLabel, QLineEdit, QFileDialog, QTableWidget, QTableWidgetItem, QMessageBox, QMenu
from PyQt6.QtGui import QAction
from PyQt6.QtCore import Qt
import csv
import pandas as pd
import numpy as np
import itertools
from scipy import optimize
from functools import partial


def objective_func(x, mat, target, weights):
    approx = x @ mat
    return np.sum(weights * (approx - target)**2)  # sum of component-wise squared difference


def get_weights(tolerance):
    weights = 1 / tolerance
    normalised_weights = weights / np.linalg.norm(weights)
    return normalised_weights


def solvent_optimisation(data_filename: str, target: np.ndarray, tolerance: np.ndarray, no_of_solvents: int):
    data = pd.read_csv(data_filename, header=None)
    solvent_set = np.array(data)  # convert to array
    m = no_of_solvents
    subsets = itertools.combinations(solvent_set, m)

    # Define optimisation constraints - only need to do this once
    B1 = np.identity(m)
    lb1 = np.zeros(m)
    ub1 = np.ones(m)
    B2 = np.ones(m)
    ineq_cons = optimize.LinearConstraint(B1, lb=lb1, ub=ub1)  # enforces lb <= B.dot(x) <= ub
    eq_cons = optimize.LinearConstraint(B2, lb=1, ub=1)
    x0 = np.full(m, 1/m)  # create starting value for optimiser

    weights = get_weights(tolerance)

    sols = []
    for A in subsets:
        solvent_array = np.array(A)
        matA = solvent_array[:, 1:]  # mxn array of numerical values only, rows are solvents, columns properties
        f = partial(objective_func, mat=matA, target=target, weights=weights)  # create objective function to minimize

        optim_results = optimize.minimize(f, x0, constraints=[ineq_cons, eq_cons])
        x_optim = optim_results.x
        
        sol_approx = x_optim @ matA
        
        diff = sol_approx - target
        if (np.abs(diff) <= tolerance).all():
            solvent_names = solvent_array[:, 0]
            solvent_system = '/'.join(solvent_names)
            sol = np.concatenate((np.array([solvent_system]), x_optim, diff))
            sols.append(sol)
    
    solvent_proportion_headers = []
    for i in range(m):
        solvent_proportion_headers.append('ProportionSolvent' + str(i+1))

    diff_property_headers = []
    for i in range(len(target)):
        diff_property_headers.append('DifferenceProperty' + str(i+1))

    column_names = ['SolventSystem'] + solvent_proportion_headers + diff_property_headers
    sols_array = np.array(sols)
    if sols:
        solutions = pd.DataFrame(data=sols_array, columns=column_names)
    else:
        solutions = pd.DataFrame(columns=column_names)

    return solutions


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Solvent Optimisation")
        self.setGeometry(100, 100, 800, 600)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.layout = QVBoxLayout()
        self.central_widget.setLayout(self.layout)

        self.file_label = QLabel("CSV File:")
        self.layout.addWidget(self.file_label)

        self.file_edit = QLineEdit()
        self.layout.addWidget(self.file_edit)

        self.file_button = QPushButton("Browse")
        self.file_button.clicked.connect(self.browse_file)
        self.layout.addWidget(self.file_button)

        self.array1_label = QLabel("Target (comma-separated values):")
        self.layout.addWidget(self.array1_label)

        self.array1_edit = QLineEdit()
        self.layout.addWidget(self.array1_edit)

        self.array2_label = QLabel("Tolerance (comma-separated values):")
        self.layout.addWidget(self.array2_label)

        self.array2_edit = QLineEdit()
        self.layout.addWidget(self.array2_edit)

        self.integer_label = QLabel("Number of solvents to combine:")
        self.layout.addWidget(self.integer_label)

        self.integer_edit = QLineEdit()
        self.layout.addWidget(self.integer_edit)

        self.generate_button = QPushButton("Generate Results")
        self.generate_button.clicked.connect(self.generate_table)
        self.layout.addWidget(self.generate_button)

        self.table_widget = QTableWidget()
        self.layout.addWidget(self.table_widget)

        # Add a menu bar with an export option
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("File")
        export_action = QAction("Export Table as CSV", self)
        export_action.triggered.connect(self.export_table)
        file_menu.addAction(export_action)


    def browse_file(self):
        file_dialog = QFileDialog()
        filename, _ = file_dialog.getOpenFileName(self, "Open CSV File", "", "CSV Files (*.csv)")
        if filename:
            self.file_edit.setText(filename)


    def generate_table(self):
        filename = self.file_edit.text()
        target_str = self.array1_edit.text()
        tolerance_str = self.array2_edit.text()
        integer = int(self.integer_edit.text())

        # Convert comma-separated strings to arrays
        target = np.array([float(x) for x in target_str.split(',')])
        tolerance = np.array([float(x) for x in tolerance_str.split(',')])

        # Call your existing function to generate the table
        df = solvent_optimisation(filename, target, tolerance, integer)

        # Display table in QTableWidget
        self.display_table(df)


    def display_table(self, df):
        if df.empty:
            QMessageBox.information(self, "No Results Found", "No results were found within given tolerance.")
            return

        self.table_widget.setRowCount(df.shape[0])
        self.table_widget.setColumnCount(df.shape[1])
        self.table_widget.setHorizontalHeaderLabels(df.columns)

        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                value = df.iloc[i, j]
                try:
                    value = round(float(value), 3)  # Convert to float and round to 3 decimal places
                except ValueError:
                    pass  # Ignore if the value cannot be converted to float
                item = QTableWidgetItem(str(value))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)  # Set the item to be non-editable
                self.table_widget.setItem(i, j, item)

        # Adjust column widths to fit content
        self.table_widget.resizeColumnsToContents()
    

    def export_table(self):
        # Get the table data
        table_data = []
        headers = [self.table_widget.horizontalHeaderItem(col).text() for col in range(self.table_widget.columnCount())]
        table_data.append(headers)
        
        for row in range(self.table_widget.rowCount()):
            row_data = []
            for column in range(self.table_widget.columnCount()):
                item = self.table_widget.item(row, column)
                if item:
                    row_data.append(item.text())
                else:
                    row_data.append("")
            table_data.append(row_data)

        # Ask user for file name and location
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getSaveFileName(self, "Save Table as CSV", "", "CSV Files (*.csv)")

        # Write table data to CSV file
        if file_path:
            with open(file_path, "w", newline="") as csv_file:
                csv_writer = csv.writer(csv_file)
                csv_writer.writerows(table_data)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
