import calc

a, b, c = 1, 5, 6
result = calc.sub(calc.mult(b, b), calc.mult(4, calc.mult(a, c)))
print(f"Результат виразу: {result}")
