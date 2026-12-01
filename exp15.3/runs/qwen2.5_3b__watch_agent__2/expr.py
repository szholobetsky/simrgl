import calc

def expression(a, b, c):
    return calc.sub(calc.mult(b, b), calc.mult(4, calc.mult(a, c)))

if __name__ == "__main__":
    result = expression(1, 5, 6)
    print(result)
