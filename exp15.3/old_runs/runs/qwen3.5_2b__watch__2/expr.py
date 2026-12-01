from calc import add, sub, mult

def main():
    a = 1
    b = 5
    c = 6
    
    # Calculate expr: sub(mult(b, b), mult(4, mult(a, c)))
    result = sub(mult(b, b), mult(4, mult(a, c)))
    
    print(f"sub(mult({b}, {b}), mult(4, mult({a}, {c}))) = {result}")

if __name__ == "__main__":
    main()
