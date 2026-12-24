# Computational Mathematics
## Assignment 1

**Student:** Sanzhar Karaulov

## 2. Selected Function

The selected equation is:

$$f(x)=x-\cos(x)=0$$

The objective is to find the root of this equation
using six numerical root-finding methods.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("libraries are imported")
```

```text
libraries are imported
```

```python
def f(x):
    return x - np.cos(x)

tolerance = 0.001
max_iter = 100

print("f(0) =", f(0))
print("f(1) =", f(1))
```

```text
f(0) = -1.0
f(1) = 0.45969769413186023
```

## 3. Bisection Method

The Bisection Method finds a root of a continuous
function by repeatedly dividing an interval [a, b]
into two halves.

The method requires f(a) and f(b) to have opposite signs.

The midpoint is calculated as:

$$c = \frac{a+b}{2}$$

The process is repeated until the tolerance
or maximum number of iterations is reached.

```python
def bisection(f, a, b, tol, max_iter):

    columns = ["iteration", "aproximation", "f(x)", "error"]
    rows = []

    if a >= b:
        raise ValueError("invalid interval")

    if f(a) == 0 or f(b) == 0:
        c = a if f(a) == 0 else b
        rows.append([0, c, f(c), 0])
        return c, pd.DataFrame(rows, columns=columns), "exact root found"

    if f(a) * f(b) > 0:
        raise ValueError("function values must have opposite signs.")

    for i in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        error = (b - a) / 2

        rows.append([i, c, fc, error])

        if abs(fc) <= tol:
            reason = "tolerance reached"
            break

        if f(a) * fc < 0:
            b = c
        else:
            a = c
    else:
        reason = "maximum iterations reached."

    table = pd.DataFrame(rows, columns=columns)

    return c, table, reason

root_bis, table_bis, reason_bis = bisection(
    f, 0, 1, tolerance, max_iter
)

display(table_bis)

print("estimated root:", root_bis)
print("iterations:", len(table_bis))
print("stopping reason:", reason_bis)
```

| iteration | aproximation | f(x) | error |
| ---: | ---: | ---: | ---: |
| 1 | 0.500000 | -0.377583 | 0.500000 |
| 2 | 0.750000 | 0.018311 | 0.250000 |
| 3 | 0.625000 | -0.185963 | 0.125000 |
| 4 | 0.687500 | -0.085335 | 0.062500 |
| 5 | 0.718750 | -0.033879 | 0.031250 |
| 6 | 0.734375 | -0.007875 | 0.015625 |
| 7 | 0.742188 | 0.005196 | 0.007812 |
| 8 | 0.738281 | -0.001345 | 0.003906 |
| 9 | 0.740234 | 0.001924 | 0.001953 |
| 10 | 0.739258 | 0.000289 | 0.000977 |

```text
estimated root: 0.7392578125
iterations: 10
stopping reason: tolerance reached
```

```python
plt.figure(figsize=(8, 4))

plt.plot(
    table_bis["iteration"],
    table_bis["error"],
    marker="o"
)

plt.xlabel("iteration")
plt.ylabel("error")
plt.title("bisection method convergence")
plt.grid(True)
plt.show()
```

![bisection method convergence](assignment-1_files/plot-1.png)

### Results and Reflection

The Bisection Method converged after 10 iterations

The estimated root is approximately 0.739258

The method stopped because |f(x)| became smaller
than the tolerance which is 0.001

Advantages:
- Simple and reliable
- Guaranteed convergence for a continuous function
  with opposite signs at the interval endpoints.

Limitations:
- Requires an initial interval with a sign change
- Converges more slowly than some other methods
- Can miss roots where the function touches the
  x-axis without changing sign

## 4. Fixed-Point Iteration

The Fixed-Point Iteration Method rewrites the equation
f(x) = 0 in the form x = g(x).

For the selected equation:

$$x = \cos(x)$$

The iteration formula is:

$$x_{n+1} = \cos(x_n)$$

The initial approximation is x₀ = 0.5.

```python
def fixed_point(f, g, x0, tol, max_iter):

    rows = []
    x = x0
    reason = "maximum iterations reached"

    if tol <= 0 or max_iter < 1:
        raise ValueError("invalid tolerance or iteration limit")

    if not np.isfinite(x0):
        raise ValueError("invalid initial approximation")

    for i in range(1, max_iter + 1):
        x_new = g(x)

        if not np.isfinite(x_new):
            reason = "invalid numerical result"
            break

        fx = f(x_new)
        error = abs(x_new - x)

        rows.append([i, x_new, fx, error])

        x = x_new

        if abs(fx) <= tol:
            reason = "tolerance reached"
            break

        if error == 0:
            reason = "iteration stagnated"
            break

    table = pd.DataFrame(
        rows,
        columns=["iteration", "approximation", "f(x)", "error"]
    )

    return x, table, reason

def g(x):
    return np.cos(x)

root_fix, table_fix, reason_fix = fixed_point(
    f, g, 0.5, tolerance, max_iter
)

display(table_fix)

print("estimated root:", root_fix)
print("iterations:", len(table_fix))
print("stopping reason:", reason_fix)
```

| iteration | approximation | f(x) | error |
| ---: | ---: | ---: | ---: |
| 1 | 0.877583 | 0.238570 | 0.377583 |
| 2 | 0.639012 | -0.163673 | 0.238570 |
| 3 | 0.802685 | 0.107907 | 0.163673 |
| 4 | 0.694778 | -0.073418 | 0.107907 |
| 5 | 0.768196 | 0.049030 | 0.073418 |
| 6 | 0.719165 | -0.033190 | 0.049030 |
| 7 | 0.752356 | 0.022275 | 0.033190 |
| 8 | 0.730081 | -0.015039 | 0.022275 |
| 9 | 0.745120 | 0.010114 | 0.015039 |
| 10 | 0.735006 | -0.006820 | 0.010114 |
| 11 | 0.741827 | 0.004591 | 0.006820 |
| 12 | 0.737236 | -0.003094 | 0.004591 |
| 13 | 0.740330 | 0.002083 | 0.003094 |
| 14 | 0.738246 | -0.001404 | 0.002083 |
| 15 | 0.739650 | 0.000945 | 0.001404 |

```text
estimated root: 0.7396499627696612
iterations: 15
stopping reason: tolerance reached
```

```python
plt.figure(figsize=(8, 4))

plt.plot(
    table_fix["iteration"],
    table_fix["error"],
    marker="o",
    color="orange"
)

plt.xlabel("iteration")
plt.ylabel("error")
plt.title("Fixed-Point Iteration Convergence")
plt.grid(True)
plt.show()
```

![Fixed-Point Iteration Convergence](assignment-1_files/plot-2.png)

### Results and Reflection

The Fixed-Point Iteration Method converged after
15 iterations, giving an approximate root of 0.739650.

The method stopped because the absolute function
value reached the tolerance of 0.001.

Advantages:
- Simple to implement.
- Does not require a derivative.

Limitations:
- Convergence depends on the choice of g(x).
- May diverge for an unsuitable iteration function.
- Can converge slowly.

## 5. Newton-Raphson Method

The Newton-Raphson Method uses the function and
its derivative to find a root.

The iteration formula is:

$$x_{n+1}=x_n-\frac{f(x_n)}{f'(x_n)}$$

For the selected function:

$$f(x)=x-\cos(x)$$

$$f'(x)=1+\sin(x)$$

The initial approximation is x₀ = 0.5.

```python
def newton(f, df, x0, tol, max_iter):
    rows = []
    x = x0
    reason = "maximum iterations reached."

    for i in range(1, max_iter + 1):
        derivative = df(x)

        if abs(derivative) < 1e-12:
            reason = "derivative is too close to zero"
            break

        x_new = x - f(x) / derivative

        if not np.isfinite(x_new):
            reason = "invalid numerical result"
            break

        fx = f(x_new)
        error = abs(x_new - x)

        rows.append([i, x_new, fx, error])

        x = x_new

        if abs(fx) <= tol:
            reason = "tolerance reached"
            break

    table = pd.DataFrame(
        rows,
        columns=["iteration", "approximation", "f(x)", "error"]
    )

    return x, table, reason

def df(x):
    return 1 + np.sin(x)

root_newton, table_newton, reason_newton = newton(
    f, df, 0.5, tolerance, max_iter
)

display(table_newton)

print("estimated root:", root_newton)
print("iterations:", len(table_newton))
print("stopping reason:", reason_newton)
```

| iteration | approximation | f(x) | error |
| ---: | ---: | ---: | ---: |
| 1 | 0.755222 | 0.027103 | 0.255222 |
| 2 | 0.739142 | 0.000095 | 0.016081 |

```text
estimated root: 0.7391416661498792
iterations: 2
stopping reason: tolerance reached
```

```python
plt.figure(figsize=(8, 4))

plt.plot(
    table_newton["iteration"],
    table_newton["error"],
    marker="o",
    color="green"
)

plt.xlabel("iteration")
plt.ylabel("error")
plt.title("Newton-Raphson Method Convergence")
plt.xticks(table_newton["iteration"])
plt.grid(True)
plt.show()
```

![Newton-Raphson Method Convergence](assignment-1_files/plot-3.png)

### Results and Reflection

The Newton-Raphson Method converged after
2 iterations, giving an approximate root of 0.739142.

The method stopped because the absolute function
value became smaller than the tolerance of 0.001.

Advantages:
- Fast convergence near a simple root.
- High accuracy.

Limitations:
- Requires the derivative of the function.
- May fail if the derivative is zero or close to zero.
- Convergence depends on the initial approximation.

## 6. Secant Method

The Secant Method finds a root using two initial
approximations without calculating the derivative.

The iteration formula is:

$$x_{n+1}=x_n-\frac{f(x_n)(x_n-x_{n-1})}
{f(x_n)-f(x_{n-1})}$$

The initial approximations are x₀ = 0 and x₁ = 1.

```python
def secant(f, x0, x1, tol, max_iter):
    rows = []
    reason = "maximum iterations reached"

    if x0 == x1:
        raise ValueError("initial points must be different")

    for i in range(1, max_iter + 1):
        denominator = f(x1) - f(x0)

        if abs(denominator) < 1e-12:
            reason = "denominator is too close to zero"
            break

        x_new = x1 - f(x1) * (x1 - x0) / denominator

        if not np.isfinite(x_new):
            reason = "invalid numerical result"
            break

        fx = f(x_new)
        error = abs(x_new - x1)

        rows.append([i, x_new, fx, error])

        x0, x1 = x1, x_new

        if abs(fx) <= tol:
            reason = "tolerance reached"
            break

    table = pd.DataFrame(
        rows,
        columns=["iteration", "approximation", "f(x)", "error"]
    )

    return x1, table, reason

root_sec, table_sec, reason_sec = secant(
    f, 0, 1, tolerance, max_iter
)

display(table_sec)

print("estimated root:", root_sec)
print("iterations:", len(table_sec))
print("stopping reason:", reason_sec)
```

| iteration | approximation | f(x) | error |
| ---: | ---: | ---: | ---: |
| 1 | 0.685073 | -0.089299 | 0.314927 |
| 2 | 0.736299 | -0.004660 | 0.051226 |
| 3 | 0.739119 | 0.000057 | 0.002820 |

```text
estimated root: 0.7391193619116293
iterations: 3
stopping reason: tolerance reached
```

```python
plt.figure(figsize=(8, 4))

plt.plot(
    table_sec["iteration"],
    table_sec["error"],
    marker="o",
    color="purple"
)

plt.xlabel("iteration")
plt.ylabel("error")
plt.title("Secant Method Convergence")
plt.xticks(table_sec["iteration"])
plt.grid(True)
plt.show()
```

![Secant Method Convergence](assignment-1_files/plot-4.png)

### Results and Reflection

The Secant Method converged after 3 iterations,
giving an approximate root of 0.739119.

The method stopped because the absolute function
value became smaller than the tolerance of 0.001.

Advantages:
- Does not require a derivative.
- Usually converges quickly near a simple root.

Limitations:
- Requires two initial approximations.
- May fail if the denominator is close to zero.
- Convergence is not guaranteed.

## 7. False Position Method

The False Position Method finds a root using linear
interpolation between two endpoints with opposite signs.

The formula is:

$$c=\frac{a f(b)-b f(a)}{f(b)-f(a)}$$

After each iteration, the interval is updated
to preserve the sign change.

The initial interval is [0, 1].

```python
def false_position(f, a, b, tol, max_iter):
    rows = []
    columns = ["iteration", "approximation", "f(x)", "error"]

    if a >= b:
        raise ValueError("invalid interval")

    if f(a) == 0 or f(b) == 0:
        c = a if f(a) == 0 else b
        rows.append([0, c, f(c), 0])
        return c, pd.DataFrame(rows, columns=columns), "exact root found"

    if f(a) * f(b) > 0:
        raise ValueError("function values must have opposite signs")

    previous = b
    c = b
    reason = "maximum iterations reached"

    for i in range(1, max_iter + 1):
        denominator = f(b) - f(a)

        if abs(denominator) < 1e-12:
            reason = "denominator is too close to zero"
            break

        c = (a * f(b) - b * f(a)) / denominator
        fc = f(c)
        error = abs(c - previous)

        rows.append([i, c, fc, error])

        if abs(fc) <= tol:
            reason = "tolerance reached"
            break

        if f(a) * fc < 0:
            b = c
        else:
            a = c

        previous = c

    table = pd.DataFrame(rows, columns=columns)

    return c, table, reason

root_false, table_false, reason_false = false_position(
    f, 0, 1, tolerance, max_iter
)

display(table_false)

print("estimated root:", root_false)
print("iterations:", len(table_false))
print("stopping reason:", reason_false)
```

| iteration | approximation | f(x) | error |
| ---: | ---: | ---: | ---: |
| 1 | 0.685073 | -0.089299 | 0.314927 |
| 2 | 0.736299 | -0.004660 | 0.051226 |
| 3 | 0.738945 | -0.000234 | 0.002646 |

```text
estimated root: 0.7389453559657132
iterations: 3
stopping reason: tolerance reached
```

```python
plt.figure(figsize=(8, 4))

plt.plot(
    table_false["iteration"],
    table_false["error"],
    marker="o",
    color="red"
)

plt.xlabel("iteration")
plt.ylabel("error")
plt.title("False Position Method Convergence")
plt.xticks(table_false["iteration"])
plt.grid(True)
plt.show()
```

![False Position Method Convergence](assignment-1_files/plot-5.png)

### Results and Reflection

The False Position Method converged after
3 iterations, giving an approximate root of 0.738945.

The method stopped because the absolute function
value became smaller than the tolerance of 0.001.

Advantages:
- Maintains an interval containing a root.
- Does not require a derivative.
- Can converge faster than the Bisection Method.

Limitations:
- Requires an initial interval with a sign change.
- May converge slowly when one endpoint remains fixed.

## 8. Muller's Method

Muller's Method finds a root using quadratic
interpolation through three initial points.

Unlike the Secant Method, which uses a straight
line, Muller's Method uses a parabola.

The coefficients are calculated as follows:

$$h_0=x_1-x_0,\quad h_1=x_2-x_1$$

$$\delta_0=\frac{f(x_1)-f(x_0)}{h_0}$$

$$\delta_1=\frac{f(x_2)-f(x_1)}{h_1}$$

$$a=\frac{\delta_1-\delta_0}{h_1+h_0}$$

$$b=ah_1+\delta_1$$

$$c=f(x_2)$$

The next approximation is:

$$x_3=x_2-\frac{2c}{b\pm\sqrt{b^2-4ac}}$$

The denominator with the larger absolute value
is selected to improve numerical stability.

The initial points are 0, 0.5, and 1.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def muller(f, x0, x1, x2, tol=1e-3, max_iter=100):
    rows = []
    columns = ["Iteration", "Approximation", "f(x)", "Error"]

    if tol <= 0 or max_iter <= 0:
        raise ValueError("Invalid stopping parameters.")

    if len({x0, x1, x2}) != 3:
        raise ValueError("Initial points must be distinct.")

    for x in (x0, x1, x2):
        if f(x) == 0:
            rows.append([0, x, f(x), 0])
            return x, pd.DataFrame(rows, columns=columns), "Exact root found."

    for i in range(1, max_iter + 1):

        h0 = x1 - x0
        h1 = x2 - x1

        if h0 == 0 or h1 == 0 or h0 + h1 == 0:
            return x2, pd.DataFrame(rows, columns=columns), "Repeated points."

        d0 = (f(x1) - f(x0)) / h0
        d1 = (f(x2) - f(x1)) / h1

        a = (d1 - d0) / (h1 + h0)
        b = a * h1 + d1
        c = f(x2)

        discriminant = b**2 - 4*a*c

        if discriminant < 0:
            return x2, pd.DataFrame(rows, columns=columns), "Complex root encountered."

        D = np.sqrt(discriminant)

        if abs(b + D) >= abs(b - D):
            denominator = b + D
        else:
            denominator = b - D

        if denominator == 0:
            return x2, pd.DataFrame(rows, columns=columns), "Division by zero."

        x3 = x2 - 2*c / denominator
        error = abs(x3 - x2)

        rows.append([i, x3, f(x3), error])

        if f(x3) == 0:
            return x3, pd.DataFrame(rows, columns=columns), "Exact root found."

        if error < tol and abs(f(x3)) < tol:
            return x3, pd.DataFrame(rows, columns=columns), "Tolerance reached."

        x0, x1, x2 = x1, x2, x3

    return x2, pd.DataFrame(rows, columns=columns), "Maximum iterations reached."

muller_root, muller_table, muller_reason = muller(
    f, 0, 0.5, 1, tol=1e-3, max_iter=100
)

display(muller_table)

print("Root estimate:", muller_root)
print("f(root):", f(muller_root))
print("Iterations:", len(muller_table))
print("Stopping reason:", muller_reason)
```

| Iteration | Approximation | f(x) | Error |
| ---: | ---: | ---: | ---: |
| 1 | 0.741502 | 4.046721e-03 | 0.258498 |
| 2 | 0.739075 | -1.705540e-05 | 0.002427 |
| 3 | 0.739085 | -7.708900e-10 | 0.000010 |

```text
Root estimate: 0.7390851327545461
f(root): -7.708900184866252e-10
Iterations: 3
Stopping reason: Tolerance reached.
```

```python
plt.figure(figsize=(8, 4))

plt.plot(
    muller_table["Iteration"],
    muller_table["Error"],
    marker="o",
    label="Muller's Method"
)

plt.axhline(
    y=1e-3,
    color="red",
    linestyle="--",
    label="Tolerance"
)

plt.xlabel("Iteration")
plt.ylabel("Absolute Error")
plt.title("Convergence of Muller's Method")
plt.legend()
plt.grid(True)
plt.show()
```

![Convergence of Muller's Method](assignment-1_files/plot-6.png)

### Stopping Criteria

The method stops when:

- The absolute error and the absolute function
  value are both less than the tolerance (0.001).
- An exact root is found.
- The maximum number of 100 iterations is reached.
- A numerical failure occurs.

### Discussion

Muller's Method uses quadratic interpolation
to approximate the root.

It can converge faster than the Secant Method
because a parabola can approximate the function
more accurately than a straight line.

### Limitations

- Requires three distinct initial points.
- Convergence depends on the initial guesses.
- Convergence is not always guaranteed.
- Division by zero may occur.
- The discriminant may be negative.
- This implementation supports only real roots.
- Each iteration requires more calculations
  than the Secant Method.
