"""Allow ``python -m frsarl ...`` as an alternative to the ``frsarl`` command."""

import sys

from frsarl.cli import main

sys.exit(main())
