"""
PKCERT AI & Software Development Internship
Task 04 - NumPy & Pandas for Data Analysis
Part A: NumPy Fundamentals (40 Marks)
"""

import numpy as np
import time

print("=" * 70)
print("PART A: NUMPY FUNDAMENTALS")
print("=" * 70)

# -----------------------------------------------------------------------
# 1. Creating 1D and multi-dimensional NumPy arrays using different methods
# -----------------------------------------------------------------------
print("\n--- 1. Creating NumPy Arrays ---\n")

# 1D array from a Python list
arr_1d = np.array([1, 2, 3, 4, 5])
print("1D array from list:", arr_1d)

# 2D array (matrix) from nested list
arr_2d = np.array([[1, 2, 3], [4, 5, 6]])
print("\n2D array from nested list:\n", arr_2d)

# 3D array
arr_3d = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
print("\n3D array:\n", arr_3d)

# Arrays generated with built-in NumPy functions
zeros_arr = np.zeros((2, 3))
ones_arr = np.ones((3, 3))
identity_arr = np.eye(3)
range_arr = np.arange(0, 20, 2)          # start, stop, step
linspace_arr = np.linspace(0, 1, 5)      # evenly spaced values
random_arr = np.random.randint(1, 100, size=(3, 3))
full_arr = np.full((2, 2), 7)

print("\nZeros array:\n", zeros_arr)
print("\nOnes array:\n", ones_arr)
print("\nIdentity matrix:\n", identity_arr)
print("\narange(0, 20, 2):", range_arr)
print("\nlinspace(0, 1, 5):", linspace_arr)
print("\nRandom 3x3 integer array:\n", random_arr)
print("\nFull array (filled with 7):\n", full_arr)

# -----------------------------------------------------------------------
# 2. Array indexing, slicing, reshaping, and mathematical operations
# -----------------------------------------------------------------------
print("\n--- 2. Indexing, Slicing, Reshaping & Math Operations ---\n")

arr = np.arange(1, 13)
print("Original array:", arr)

# Indexing
print("Element at index 0:", arr[0])
print("Element at index -1 (last):", arr[-1])

# Slicing
print("Slice [2:7]:", arr[2:7])
print("Slice with step [0:12:3]:", arr[0:12:3])

# Reshaping
reshaped = arr.reshape(3, 4)
print("\nReshaped to (3,4):\n", reshaped)

# 2D indexing & slicing
print("\nElement at row 1, col 2:", reshaped[1, 2])
print("Row 0:", reshaped[0, :])
print("Column 1:", reshaped[:, 1])
print("Sub-matrix (rows 0-1, cols 1-3):\n", reshaped[0:2, 1:4])

# Mathematical operations
a = np.array([1, 2, 3, 4])
b = np.array([10, 20, 30, 40])
print("\na =", a, " b =", b)
print("a + b =", a + b)
print("a - b =", a - b)
print("a * b =", a * b)
print("a / b =", a / b)
print("a ** 2 =", a ** 2)
print("sqrt(a) =", np.sqrt(a))
print("sum(a) =", np.sum(a), " mean(a) =", np.mean(a), " std(a) =", np.std(a))

# -----------------------------------------------------------------------
# 3. Broadcasting demonstration
# -----------------------------------------------------------------------
print("\n--- 3. Broadcasting ---\n")

# Broadcasting a scalar over a matrix
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print("Matrix:\n", matrix)
print("\nMatrix + 10 (scalar broadcast):\n", matrix + 10)

# Broadcasting a 1D array over a 2D array (row-wise)
row_vector = np.array([1, 0, -1])
print("\nRow vector:", row_vector)
print("Matrix + row_vector (broadcast across rows):\n", matrix + row_vector)

# Broadcasting a column vector
col_vector = np.array([[100], [200], [300]])
print("\nColumn vector:\n", col_vector)
print("Matrix + col_vector (broadcast across columns):\n", matrix + col_vector)

print("""
Advantages of broadcasting:
- Avoids writing explicit loops to match array shapes, so code is shorter
  and easier to read.
- NumPy handles shape expansion internally in optimized C code, which is
  far faster than manual Python-level looping.
- Reduces memory usage because NumPy does not physically replicate the
  smaller array; it only simulates the expansion during the operation.
""")

# -----------------------------------------------------------------------
# 4. Vectorized operations vs traditional loops
# -----------------------------------------------------------------------
print("--- 4. Vectorized Operations vs Traditional Loops ---\n")

n = 2_000_000
big_a = np.random.rand(n)
big_b = np.random.rand(n)

# Traditional loop approach
start = time.time()
loop_result = [0.0] * n
for i in range(n):
    loop_result[i] = big_a[i] + big_b[i]
loop_time = time.time() - start

# Vectorized approach
start = time.time()
vector_result = big_a + big_b
vector_time = time.time() - start

print(f"Loop-based addition time      : {loop_time:.4f} seconds")
print(f"Vectorized (NumPy) addition time: {vector_time:.6f} seconds")
print(f"Vectorized operation is approximately {loop_time / vector_time:.1f}x faster")

# -----------------------------------------------------------------------
# 5. Linear algebra operations
# -----------------------------------------------------------------------
print("\n--- 5. Linear Algebra Operations ---\n")

vec1 = np.array([1, 2, 3])
vec2 = np.array([4, 5, 6])
print("vec1 =", vec1, " vec2 =", vec2)
print("Dot product (vec1 . vec2):", np.dot(vec1, vec2))

mat_a = np.array([[1, 2], [3, 4]])
mat_b = np.array([[5, 6], [7, 8]])
print("\nMatrix A:\n", mat_a)
print("Matrix B:\n", mat_b)

print("\nMatrix multiplication (A @ B):\n", np.matmul(mat_a, mat_b))
print("\nTranspose of A:\n", mat_a.T)

det_a = np.linalg.det(mat_a)
print(f"\nDeterminant of A: {det_a:.2f}")

if det_a != 0:
    inv_a = np.linalg.inv(mat_a)
    print("Inverse of A:\n", inv_a)
    print("Verification A @ inv(A) (should be identity):\n", np.round(mat_a @ inv_a, 2))
else:
    print("Matrix A is singular; inverse does not exist.")

print("\n" + "=" * 70)
print("END OF PART A")
print("=" * 70)
