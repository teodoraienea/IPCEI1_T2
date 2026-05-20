# core\_util.c

Summary

| [core\_util.c](#core_util.c)   |                                                         |
|--------------------------------|---------------------------------------------------------|
| [Functions](#Functions)        |                                                         |
| [get\_seed](#get_seed)         | Get a values that cannot be determined at compile time. |
| [crc*](#crc*)                  | Service functions to calculate 16b CRC code.            |

### Functions

### get\_seed

Get a values that cannot be determined at compile time.

#### Since different embedded systems and compilers are used, 3 different methods are provided

|   1 | Using a volatile variable.  This method is only valid if the compiler is forced to generate code that reads the value of a volatile variable from memory at run time.  Please note, if using this method, you would need to modify core_portme.c to generate training profile.   |
|-----|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|   2 | Command line arguments.  This is the preferred method if command line arguments are supported.                                                                                                                                                                                   |
|   3 | System function.  If none of the first 2 methods is available on the platform, a system function which is not a stub can be used.                                                                                                                                                |

e.g. read the value on GPIO pins connected to switches, or invoke special simulator functions.

### crc*

Service functions to calculate 16b CRC code.

[Copyright 2009 EEMBC](http://www.naturaldocs.org/)

CoreMark

(c) EEMBC

[CoreMark](readme-txt.html)

[Release Notes](release_notes-txt.html)

[Source](javascript:ToggleMenu('MGroupContent2'))

[core\_list\_join.c](core_list_join-c.html)

[core\_main.c](core_main-c.html)

[core\_matrix.c](core_matrix-c.html)

[core\_portme.mak](PIC32\core_portme-mak.html)

[core\_state.c](core_state-c.html)

core\_util.c

[coremark.h](coremark-h.html)

[Porting](javascript:ToggleMenu('MGroupContent1'))

[PORT\_DIR/ core\_portme.c](linux\core_portme-c.html)

[PORT\_DIR/ core\_portme.h](linux\core_portme-h.html)

[PORT\_DIR/ core\_portme.mak](linux\core_portme-mak.html)

[Index](javascript:ToggleMenu('MGroupContent3'))

[Everything](..\index\General.html)

[Files](..\index\Files.html)

[Functions](..\index\Functions.html)

[Types](..\index\Types.html)

[Configurations](..\index\Configuration.html)

[Variables](..\index\Variables.html)

[Build Targets](..\index\BuildTargets.html)

Search

Everything

Build Targets

Configuration

Files

Functions

Types

Variables

[Close](javascript:searchPanel.CloseResultsWindow())