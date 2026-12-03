'''

    This file contains a simple progress bar for the loops of the calculations.

    This set of functions requires the followin external libraries: none
'''



def Progress_bar(i: int, N: int, text="", length=40):

    # Print |#####-----| xx.xx% on the same line, i = 1, ..., N
    # ---------------------------------------------------------------------------------------
    done = int(length * i / N)

    print("\r{} |{}{}| {:6.2%}".format(text, "#" * done, "-" * (length - done), i / N),

          end="\n" if i == N else "", flush=True)
    # ---------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("WARNING: No main() in Progress_bar.py!")
#--------------------------------------------------------------------------------------------
