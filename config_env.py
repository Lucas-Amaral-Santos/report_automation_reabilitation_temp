import os

DB_URL = os.getenv("DB_URL", "mysql+pymysql://afr02:La12345@mysql20-farm1.kinghost.net:3306/afr02?charset=utf8mb4")
TABLE_NAME = os.getenv("TABLE_NAME", "agendamentos")