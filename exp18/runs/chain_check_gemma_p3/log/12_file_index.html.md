# 12_file_index.html  (190 s, prompt 89 t, answer 1279 t)
model: gemma4:e4b

## system
Write the complete file templates/index.html from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of templates/index.html:
File: templates/index.html

Functions/Methods/Classes: None

Imports: None

Signatures: None

Steps: None

## answer
```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Home</title>
    <style>
        body {
            font-family: sans-serif;
            margin: 0;
            padding: 0;
            background-color: #f4f4f9;
            color: #333;
        }
        header {
            background-color: #333;
            color: white;
            padding: 1em 0;
            text-align: center;
        }
        header h1 {
            margin: 0;
            font-size: 2.5em;
        }
        nav {
            background-color: #555;
            color: white;
            padding: 0.5em 0;
            text-align: center;
        }
        nav a {
            color: white;
            text-decoration: none;
            padding: 0 15px;
            margin: 0 5px;
            font-weight: bold;
        }
        nav a:hover {
            background-color: #777;
        }
        .container {
            width: 80%;
            margin: 20px auto;
            padding: 20px;
            background-color: white;
            box-shadow: 0 0 10px rgba(0, 0, 0, 0.1);
            border-radius: 8px;
        }
        .hero {
            text-align: center;
            padding: 40px 20px;
            background-color: #e9ecef;
            border-radius: 8px;
            margin-bottom: 30px;
        }
        .hero h2 {
            color: #333;
            font-size: 2em;
            margin-bottom: 10px;
        }
        .hero p {
            font-size: 1.1em;
            color: #666;
        }
        .card-section {
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
            justify-content: center;
        }
        .card {
            background-color: #fff;
            border: 1px solid #ddd;
            border-radius: 8px;
            padding: 20px;
            width: 30%;
            min-width: 280px;
            box-shadow: 0 2px 5px rgba(0, 0, 0, 0.05);
            transition: transform 0.2s;
        }
        .card:hover {
            transform: translateY(-5px);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        }
        .card h3 {
            color: #007bff;
            margin-top: 0;
        }
        .card p {
            color: #555;
        }
        .btn {
            display: inline-block;
            padding: 10px 20px;
            margin-top: 15px;
            background-color: #28a745;
            color: white;
            text-decoration: none;
            border-radius: 5px;
            transition: background-color 0.2s;
        }
        .btn:hover {
            background-color: #218838;
        }
        footer {
            text-align: center;
            padding: 20px;
            background-color: #333;
            color: white;
            margin-top: 40px;
        }
    </style>
</head>
<body>
    <header>
        <h1>My Awesome Website</h1>
    </header>

    <nav>
        <a href="index.html">Home</a>
        <a href="about.html">About</a>
        <a href="services.html">Services</a>
        <a href="contact.html">Contact</a>
    </nav>

    <div class="container">
        <section class="hero">
            <h2>Welcome to Our Platform!</h2>
            <p>Discover the best solutions for all your needs. We are dedicated to providing quality and excellence.</p>
        </section>

        <section class="card-section">
            <div class="card">
                <h3>Feature One</h3>
                <p>Learn about our first amazing feature. It solves common problems efficiently and reliably.</p>
                <a href="#" class="btn">Learn More</a>
            </div>
            <div class="card">
                <h3>Feature Two</h3>
                <p>Explore our second powerful tool. Designed with the user experience in mind.</p>
                <a href="#" class="btn">Get Started</a>
            </div>
            <div class="card">
                <h3>Feature Three</h3>
                <p>Discover our unique offering. Combining technology with creativity for best results.</p>
                <a href="#" class="btn">View Details</a>
            </div>
        </section>
    </div>

    <footer>
        <p>&copy; 2024 My Awesome Website. All rights reserved.</p>
    </footer>
</body>
</html>
```
