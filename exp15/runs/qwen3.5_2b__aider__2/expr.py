from calc import add, sub, mult

if __name__ == "__main__":
    a = 1
    b = 5
    c = 6
    
    result = sub(mult(b, b), mult(4, mult(a, c)))
    print(result)
