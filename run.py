from miner import WebMiner

if __name__ == '__main__':
    urls = ["https://news.climate.columbia.edu/2021/02/25/carbon-dioxide-cause-global-warming/",
            "https://apnews.com/article/poll-extreme-cold-climate-change-4899de252a4107ee529e2f134fb68f59",
            "https://www.un.org/en/climatechange/what-is-climate-change",
            "https://www.usatoday.com/story/news/nation/2025/02/28/ice-age-prediction-climate-change/80840180007/",
            "https://www.climatechangenews.com/2025/02/28/risk-of-financial-fallout-may-deter-argentina-from-leaving-paris-agreement/",
            "https://www.bbc.com/news/science-environment-24021772",
            "https://www.nrdc.org/stories/what-are-causes-climate-change",
            "https://wmo.int/media/news/climate-change-impacts-grip-globe-2024",
            "https://news.climate.columbia.edu/2019/12/27/climate-change-impacts-everyone/",
            "https://byjus.com/biology/global-warming/",
            "https://royalsociety.org/news-resources/projects/climate-change-evidence-causes/basics-of-climate-change/",
            "https://www.enelgreenpower.com/learning-hub/energy-transition/climate-change-causes-consequences",
            "https://www.climaterealityproject.org/blog/7-effects-climate-change-already-seeing#:~:text=Warming%20temperatures%20in%20some%20areas%2C%20like%20the,have%20pollen%20allergies%20might%20experience%20more%20intense",
            "https://www.metoffice.gov.uk/weather/climate-change/effects-of-climate-change",
            "https://climate.ec.europa.eu/climate-change/causes-climate-change_en#:~:text=Burning%20fossil%20fuels%2C%20cutting%20down%20forests%20and,increasing%20the%20greenhouse%20effect%20and%20global%20warming."]

    miner = WebMiner()
    result = miner.mine(urls)
    print(result.cf_counter)
    result.generate_wordcloud()
