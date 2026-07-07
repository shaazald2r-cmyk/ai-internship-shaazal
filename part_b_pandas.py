"""
PKCERT AI & Software Development Internship
Task 04 - NumPy & Pandas for Data Analysis
Part B: Pandas Fundamentals (30 Marks)
"""

import pandas as pd
import numpy as np

print("=" * 70)
print("PART B: PANDAS FUNDAMENTALS")
print("=" * 70)

# -----------------------------------------------------------------------
# 1. Creating and manipulating Series and DataFrames
# -----------------------------------------------------------------------
print("\n--- 1. Creating & Manipulating Series and DataFrames ---\n")

# Series from a list
series_from_list = pd.Series([10, 20, 30, 40], name="scores")
print("Series from list:\n", series_from_list)

# Series with custom index
series_custom_index = pd.Series([85, 90, 78], index=["Ali", "Sara", "Ahmed"])
print("\nSeries with custom index:\n", series_custom_index)

# DataFrame from a dictionary
data = {
    "Name": ["Ali", "Sara", "Ahmed", "Fatima", "Bilal"],
    "Age": [22, 25, 21, 23, 24],
    "Department": ["CS", "AI", "CS", "SE", "AI"],
    "Score": [85, 92, 78, 88, 95],
}
df = pd.DataFrame(data)
print("\nDataFrame created from dictionary:\n", df)

# Adding a new column
df["Passed"] = df["Score"] >= 80
print("\nDataFrame after adding a 'Passed' column:\n", df)

# Modifying a column
df["Score_Percentage"] = df["Score"].apply(lambda x: f"{x}%")
print("\nDataFrame after adding a formatted column:\n", df)

# Dropping a column
df_dropped = df.drop(columns=["Score_Percentage"])
print("\nDataFrame after dropping a column:\n", df_dropped)

# -----------------------------------------------------------------------
# 2. Indexing, filtering, sorting, and selection
# -----------------------------------------------------------------------
print("\n--- 2. Indexing, Filtering, Sorting & Selection ---\n")

print("Select column 'Name':\n", df["Name"])
print("\nSelect multiple columns:\n", df[["Name", "Score"]])

# loc / iloc
print("\nRow at label index 1 (loc):\n", df.loc[1])
print("\nFirst 2 rows (iloc):\n", df.iloc[0:2])

# Filtering
high_scorers = df[df["Score"] > 85]
print("\nStudents with Score > 85:\n", high_scorers)

ai_students = df[(df["Department"] == "AI") & (df["Passed"] == True)]
print("\nAI department students who passed:\n", ai_students)

# Sorting
sorted_by_score = df.sort_values(by="Score", ascending=False)
print("\nSorted by Score (descending):\n", sorted_by_score)

sorted_by_multiple = df.sort_values(by=["Department", "Score"], ascending=[True, False])
print("\nSorted by Department then Score:\n", sorted_by_multiple)

# -----------------------------------------------------------------------
# 3. GroupBy operations
# -----------------------------------------------------------------------
print("\n--- 3. GroupBy Operations ---\n")

grouped_mean = df.groupby("Department")["Score"].mean()
print("Average score per department:\n", grouped_mean)

grouped_agg = df.groupby("Department").agg(
    Average_Score=("Score", "mean"),
    Max_Score=("Score", "max"),
    Student_Count=("Name", "count"),
)
print("\nAggregated statistics per department:\n", grouped_agg)

# -----------------------------------------------------------------------
# 4. Merging and joining DataFrames
# -----------------------------------------------------------------------
print("\n--- 4. Merge and Join Operations ---\n")

students_df = pd.DataFrame({
    "StudentID": [1, 2, 3, 4],
    "Name": ["Ali", "Sara", "Ahmed", "Fatima"],
})

grades_df = pd.DataFrame({
    "StudentID": [1, 2, 3, 5],
    "Grade": ["A", "A+", "B", "A"],
})

print("Students table:\n", students_df)
print("\nGrades table:\n", grades_df)

inner_merge = pd.merge(students_df, grades_df, on="StudentID", how="inner")
print("\nINNER merge (only matching StudentIDs):\n", inner_merge)

left_merge = pd.merge(students_df, grades_df, on="StudentID", how="left")
print("\nLEFT merge (all students, grade NaN if missing):\n", left_merge)

right_merge = pd.merge(students_df, grades_df, on="StudentID", how="right")
print("\nRIGHT merge (all grades, name NaN if student not listed):\n", right_merge)

outer_merge = pd.merge(students_df, grades_df, on="StudentID", how="outer")
print("\nOUTER merge (union of both tables):\n", outer_merge)

# join() using index
students_indexed = students_df.set_index("StudentID")
grades_indexed = grades_df.set_index("StudentID")
joined = students_indexed.join(grades_indexed, how="left")
print("\nUsing .join() on index (left join):\n", joined)

print("""
Explanation of merge results:
- INNER join keeps only StudentIDs present in BOTH tables (IDs 1, 2, 3).
- LEFT join keeps ALL students; students without a grade (Fatima, ID 4)
  get NaN in the Grade column.
- RIGHT join keeps ALL grade records; StudentID 5 has no matching name,
  so Name is NaN.
- OUTER join keeps the union of both tables, filling missing values with
  NaN wherever a match doesn't exist on either side.
""")

print("=" * 70)
print("END OF PART B")
print("=" * 70)
