# Add imports here
import nasdaqdatalink
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Specify API key
nasdaqdatalink.ApiConfig.api_key = "YOUR_NASDAQ_DATA_LINK_API_KEY"

# Sample query from nasdawdatalink documentation: see https://data.nasdaq.com/databases/ZILLOW
data = nasdaqdatalink.get_table('ZILLOW/DATA', indicator_id='ZSFH', region_id='99999')

# View the first five rows returned by the sample query
print("Sample query results:")
print(data.head(5))

# Here we convert the format returned by the API request to a dictionary to work with it
data = data.to_dict()


# 2 queries - Both with the indicator id 'ZSFH' (Single Family Home Time Series).
# One - the region_id for "Fayette County;PA;Pittsburgh, PA"
pittsburgh_data = nasdaqdatalink.get_table(
    "ZILLOW/DATA",
    indicator_id="ZSFH",
    region_id="1703",
)
#print("Sample query results:")
#print(pittsburgh_data.head(5))

# 2 - region_id for "Douglas County;KS;Lawrence, KS"
lawrence_data = nasdaqdatalink.get_table(
    "ZILLOW/DATA",
    indicator_id="ZSFH",
    region_id="1673",
)
#print("Sample query results:")
#print(lawrence_data.head(5))

# Function to Convert dataframe into dictionary, 
# Create lists for house values and dates and
# Divide values by 1000 to represent in terms of thousands of dollars
def dataframe_to_lists(data):
    data_dictionary = data.to_dict(orient="list")
    date_value_pairs = zip(
        data_dictionary["date"],
        data_dictionary["value"],
    )

    dates = []
    values = []

    for date, value in date_value_pairs:
        # Skip a row if its home value is missing.
        if value is not None:
            dates.append(date)
            values.append(value / 1000)

    return dates, values


pittsburgh_dates, pittsburgh_values = dataframe_to_lists(pittsburgh_data)
lawrence_dates, lawrence_values = dataframe_to_lists(lawrence_data)

# Plot both timeseries data on a single plot to compare - Save the plot as a png to submit to canvas
plt.figure(figsize=(12, 6))
plt.plot(
    pittsburgh_dates,
    pittsburgh_values,
    label="Fayette County, PA (Pittsburgh Metro)",
)
plt.plot(
    lawrence_dates,
    lawrence_values,
    label="Douglas County, KS (Lawrence Metro)",
)
plt.title("Single-Family Home Values Over Time")
plt.xlabel("Year")
plt.ylabel("Home Value (Thousands of Dollars)")
plt.legend()
plt.grid(True)
plt.savefig("home_values_over_time.png", dpi=300)
plt.show()
plt.close()

# Make a histogram of just the Pittsburg price values - Save the plot as a png to submit to canvas
plt.figure(figsize=(10, 6))
plt.hist(pittsburgh_values, bins=10)
plt.title("Distribution of Fayette County Home Values Over Time")
plt.xlabel("Home Value (Thousands of Dollars)")
plt.ylabel("Number of Months")
plt.savefig("pittsburgh_home_values_histogram.png", dpi=300)
plt.show()
plt.close()