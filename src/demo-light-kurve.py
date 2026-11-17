# Needed imports for the tess data 
import lightkurve as lk
from pathlib import Path
import matplotlib.pyplot as plt
import os

out_dir = Path("/app/plots")
out_dir.mkdir(parents=True, exist_ok=True) 


"""
    Read the data from the LightKurve library. 
    Currently, it is reading a data instance from the Kepler mission 
    instead of the TESS data
"""
kepler_search_result = lk.search_lightcurve('KIC 3733346', author='Kepler')

print("Kepler data example")
"""
    Print the columns and rows associated with the instance.
"""
print(kepler_search_result)

print("Tess data example")
tess_search_result = lk.search_lightcurve('TIC 150428135', mission='TESS', author='SPOC')

print(tess_search_result)
# Download the first sector only... 
lc = tess_search_result[0].download()
lc.plot()
plt.title("TESS Example")
plt.savefig(out_dir / "toi700_lc.png", dpi=150)


#  ------------- SOMETHING TO NOTICE ----------------- 
# Using a container does not work the same as a Jupyter notebook, where user can make images into the screen. 
# The work around is to make the code to plot but not to show the image, instead download the image into 
# a desired location and then see the image using the host system. 