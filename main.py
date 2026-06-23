import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 50)
print("TASK 1 - Student Grade Calculator")
print("=" * 50)

def calculate_grade(average):
    if average >= 90:
        return 'A'
    elif average >= 75:
        return 'B'
    elif average >= 60:
        return 'C'
    elif average >= 40:
        return 'D'
    else:
        return 'F'

marks = [85, 92, 78, 65, 88]
total = 0
for m in marks:
    total = total + m

average = total / len(marks)
grade = calculate_grade(average)

print("Marks:", marks)
print("Total:", total)
print("Average:", average)
print("Grade:", grade)

# TASK 2 - PART A, B, C: NumPy and Pandas and Preprocessing

print("\n" + "=" * 50)
print("TASK 2 - Dataset Setup")
print("=" * 50)

# Create DataFrame directly via dictionary (no CSV needed)
data = {
    'name':       ['Aarav', 'Bhavya', 'Chirag', 'Diya', 'Eshan',
                   'Farah', 'Gaurav', 'Hina', 'Ishan', 'Jiya'],
    'age':        [16, 17, 16, 16, 17, 16, 17, 16, 17, 16],
    'gender':     ['M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', 'F'],
    'math':       [85, 92, np.nan, 78, 88, 95, 70, 82, 78, 90],
    'science':    [90, 88, 75, 82, 92, 96, 72, np.nan, 80, 85],
    'english':    [78, 95, 80, 90, 85, 92, 68, 88, 75, 88],
    'attendance': [95, 88, 92, np.nan, 90, 85, 80, 78, 82, 92]
}

df = pd.DataFrame(data)

# ---- PART A: NumPy Operations ----
print("\n--- TASK 2A: NumPy Operations ---")

# Math column with NaN replaced by 0
math_array = np.array(df['math'].fillna(0))
print("Math Array (NaN -> 0):", math_array)
print("Mean:", np.mean(math_array))
print("Minimum:", np.min(math_array))
print("Maximum:", np.max(math_array))
print("Std Dev:", round(np.std(math_array), 2))

# 2D array: math, science, english (NaN filled with 0)
array_2d = np.array(df[['math', 'science', 'english']].fillna(0))
print("\n2D Array (math, science, english):\n", array_2d)
print("Shape:", array_2d.shape)
print("Dtype:", array_2d.dtype)

# ---- PART B: Pandas Operations ----
print("\n--- TASK 2B: Pandas Operations ---")

print("\ndf.head(5):")
print(df.head(5))

print("\ndf.info():")
df.info()

print("\ndf.describe():")
print(df.describe())

print("\nStudents with Attendance > 85:")
print(df[df['attendance'] > 85])

print("\nAverage Math Marks by Gender:")
print(df.groupby('gender')['math'].mean())

print("\nTop 3 Students by Math Marks (Descending):")
print(df.sort_values('math', ascending=False).head(3))

# ---- PART C: Data Preprocessing ----
print("\n--- TASK 2C: Data Preprocessing ---")

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Fill missing values with column mean
df['math']       = df['math'].fillna(df['math'].mean())
df['science']    = df['science'].fillna(df['science'].mean())
df['attendance'] = df['attendance'].fillna(df['attendance'].mean())

# Encode gender: M=0, F=1
df['gender'] = df['gender'].map({'M': 0, 'F': 1})

print("\nCleaned DataFrame:")
print(df)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ============================================================
# TASK 3: Data Visualization (5 Plots)
# ============================================================
print("\n" + "=" * 50)
print("TASK 3 - Generating 5 Plots...")
print("=" * 50)

names = df['name']

# --- Plot 1: Bar Chart (Student Names vs Math Marks) ---
plt.figure(figsize=(8, 5))
plt.bar(names, df['math'], color='skyblue', edgecolor='black')
plt.title('Student Names vs Math Marks')
plt.xlabel('Student Names')
plt.ylabel('Math Marks')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('plot1_bar_chart.png', dpi=150)
plt.show()
print("Plot 1 saved: plot1_bar_chart.png")

# --- Plot 2: Line Chart (Student Names vs Attendance) ---
plt.figure(figsize=(8, 5))
plt.plot(names, df['attendance'], color='green', marker='o', linewidth=2, markersize=6)
plt.title('Student Names vs Attendance (%)')
plt.xlabel('Student Names')
plt.ylabel('Attendance (%)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('plot2_line_chart.png', dpi=150)
plt.show()
print("Plot 2 saved: plot2_line_chart.png")

# --- Plot 3: Pie Chart (Gender Distribution) ---
# 0 = M, 1 = F (after encoding)
gender_counts = df['gender'].value_counts()
gender_labels = ['Male (M)', 'Female (F)']
plt.figure(figsize=(6, 6))
plt.pie(gender_counts, labels=gender_labels, autopct='%1.1f%%',
        colors=['#66b3ff', '#ff9999'], startangle=90)
plt.title('Gender Distribution')
plt.tight_layout()
plt.savefig('plot3_pie_chart.png', dpi=150)
plt.show()
print("Plot 3 saved: plot3_pie_chart.png")

# --- Plot 4: Scatter Plot (Math vs Science) ---
plt.figure(figsize=(7, 5))
plt.scatter(df['math'], df['science'], color='purple', s=80, edgecolors='black')
plt.title('Math Marks vs Science Marks')
plt.xlabel('Math Marks')
plt.ylabel('Science Marks')
plt.tight_layout()
plt.savefig('plot4_scatter_plot.png', dpi=150)
plt.show()
print("Plot 4 saved: plot4_scatter_plot.png")

# --- Plot 5: Histogram (Math Marks Distribution) ---
plt.figure(figsize=(7, 5))
plt.hist(df['math'], bins=range(60, 101, 10), color='orange',
         edgecolor='black', align='left')
plt.title('Math Marks Distribution')
plt.xlabel('Math Marks')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('plot5_histogram.png', dpi=150)
plt.show()
print("Plot 5 saved: plot5_histogram.png")

print("\n✅ Assignment 1 Complete! All outputs printed & all 5 plots saved.")