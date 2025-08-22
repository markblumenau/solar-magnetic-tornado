import datetime
from pathlib import Path
from typing import Union

import astropy.units as u
from sunpy.net import attrs, jsoc

REQUIRED_FORM = "%Y/%m/%d %H:%M:%S"


class JSOCDownloader:
    def __init__(self, email: str, verbose: bool = False):
        self.email = email
        self.client = jsoc.JSOCClient()
        self.verbose = verbose
        self.results = None
        self.requests = None
        self.dates = None

    def search(
        self,
        date_start: str = None,
        date_end: str = None,
        time_interval: int = -1,
        wavelength: int = 171,
    ):
        attr_list = [
            attrs.Time(date_start, date_end),
            attrs.jsoc.Series("aia.lev1_euv_12s"),
            attrs.Wavelength(wavelength * u.AA),
            attrs.jsoc.Notify(self.email),
            attrs.jsoc.Segment("image"),
        ]

        if time_interval != -1:
            attr_list.append(
                attrs.Sample(time_interval * u.minute),
            )

        self.results = self.client.search(*attr_list)

        if self.verbose:
            print(f"Found {len(self.results)} results from JSOC.")

        self.requests = self.client.request_data(self.results, method="url-tar")
        return self.results, self.requests

    def download(
        self, requests=None, path: Union[str, Path] = "sun_data", progress: bool = False
    ):
        if not (requests is None):
            self.requests = requests
            self.results = None  # To avoid confusion

        if self.requests is None:
            raise ValueError("You must provide requests to download.")

        # Ensure that the folder exists
        Path(path).parents[0].mkdir(parents=True, exist_ok=True)

        path = str(path)  # Has to be 'str' according to SunPy
        # See: https://docs.sunpy.org/en/stable/_modules/sunpy/net/jsoc/jsoc.html#JSOCClient

        requests.wait(verbose=self.verbose)
        if self.verbose:
            print("Start downloading")
        files = self.client.get_request(requests, progress=progress, path=path)
        if self.verbose:
            print(f"Fetched {len(files)} files.")
        self.filenames = files.data
        self.errors = files.errors
        return self.filenames, self.errors

    # Batchsize in days
    def create_batches(
        self, date_start: str = None, date_end: str = None, batchsize: int = 7
    ):
        dates = []
        current = datetime.datetime.strptime(date_start, REQUIRED_FORM)
        while True:
            date_start_batch = current.strftime(REQUIRED_FORM)
            current += datetime.timedelta(days=batchsize)
            if current >= datetime.datetime.strptime(date_end, REQUIRED_FORM):
                date_end_batch = date_end[1]
                dates += [[date_start_batch, date_end_batch]]
                break
            date_end = current.strftime(REQUIRED_FORM)
            dates += [[date_start_batch, date_end_batch]]
        self.dates = dates
        return dates

    def get_batched(
        self,
        date_start: str = None,
        date_end: str = None,
        dates_override: list = None,
        batchsize: int = 7,
        time_interval: int = -1,
        path: Union[str, Path] = "sun_data",
        create_subfolders: bool = True,
    ):
        if dates_override is None:
            if date_start is None:
                raise ValueError("You must provide start date for batch creation.")
            if date_end is None:
                date_end = datetime.datetime.now().strftime(REQUIRED_FORM)

            self.dates = self.create_batches(date_start, date_end, batchsize)
        else:
            self.dates = dates_override

        path = Path(path)
        subfolder = ""
        for date in self.dates:
            if self.verbose:
                print(date[0], "--", date[1])
            if create_subfolders:
                subfolder = self.get_foldername(date)
            results, requests = self.search(
                date[0], date[1], time_interval=time_interval
            )
            self.download(requests, path=path / subfolder)

    @staticmethod
    def get_foldername(date):
        return (
            date[0].replace("/", "_").replace(" ", "_").replace(":", "_")
            + "__"
            + date[1].replace("/", "_").replace(" ", "_").replace(":", "_")
        )
