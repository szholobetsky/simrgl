from calc import add, sub, mult, divide

def expr(a, b, c):
    inner_mult1 = mult(b, b)
    inner_mult2 = mult(4, mult(a, c))
    result = sub(inner_mult1, inner_mult2)
    return result

a = 1
b = 5
c = 6

result = expr(a, b, c)
print(result)
