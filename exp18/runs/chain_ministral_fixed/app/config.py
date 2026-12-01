DATABASE_URL = "stock.db"
import sqlite3

class DatabaseConfig:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.sqlite_manager = SQLiteManager()
        self.sqlite_manager.initialize()

class SQLiteManager:
    def __init__(self) -> None:
        self.connection = None
        self.cursor = None

    def connect(self) -> sqlite3.Connection:
        if self.connection is None:
            self.connection = sqlite3.connect(self.database_url)
        return self.connection

    def disconnect(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def create_stock_table(self) -> bool:
        conn = self.connect()
        try:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS stock_item (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_name TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                unit TEXT NOT NULL,
                low_stock_threshold INTEGER NOT NULL
            );
            """)
            conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"Error creating table: {e}")
            return False

class StockItemManager:
    def __init__(self) -> None:
        self.connection = None
        self.cursor = None

    def initialize(self) -> None:
        conn = self.connect()
        self.create_stock_table()

class Config:
    def __init__(self) -> None:
        self.DATABASE_URL = "stock.db"
        self.SQLITE_TABLE = None

    def set_database_url(self, url: str) -> None:
        self.DATABASE_URL = url

    def get_database_url(self) -> str:
        return self.DATABASE_URL

    def get_sqlite_table(self) -> sqlite3.Connection:
        return self.sqlite_manager.connect()

    def get_sqlite_cursor(self) -> sqlite3.Cursor:
        return self.sqlite_manager.connect().cursor()

    def create_sqlite_table(self) -> bool:
        return self.sqlite_manager.create_stock_table()

    def initialize_table(self) -> bool:
        conn = self.get_sqlite_table()
        try:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS stock_item (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_name TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                unit TEXT NOT NULL,
                low_stock_threshold INTEGER NOT NULL
            );
            """)
            conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"Error creating table: {e}")
            return False

    def set_table_placeholder(self) -> None:
        self.SQLITE_TABLE = """
        CREATE TABLE IF NOT EXISTS stock_item (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit TEXT NOT NULL,
            low_stock_threshold INTEGER NOT NULL
        );
        """

    def get_table_placeholder(self) -> str:
        return self.SQLITE_TABLE
