import pandas as pd
import requests


class SMTClient:
    def __init__(self, client_id: str, mirror: str = "http://api.neu-nets.com"):
        self.client_id = client_id
        self.mirror = mirror

    def search(self, **kwargs):
        return self.get_csv(**kwargs)

    def get_constraints(self):
        self.constraints = requests.get(self.mirror + "/get_constraints").json()
        return self.constraints

    def get_csv(self, **kwargs):
        dataframe = pd.read_csv(
            requests.get(
                self.mirror + "/get_csv", params={"client_id": self.client_id, **kwargs}
            )
        )
        return dataframe

    def get_total_tornadoes(self):
        return requests.get(self.mirror + "/get_get_tornadoes_count").json()[0]
