# Third-party notices

The `designs/` folder contains hardware designs and documentation written by
other people. They are redistributed here unmodified, as benchmark inputs, and
each stays under its own license. The MIT license in `LICENSE` applies only to
the SpecAlign source code (`config/`, `tools/`, `main.ipynb`).

For every design, `rtl/` and `spec/` are the upstream files. The files under
`sva/` and `plans/` are described in [Assertion and plan files](#assertion-and-plan-files).

| Folder | Upstream project | Author / copyright | License |
| --- | --- | --- | --- |
| `designs/aes` | [OpenTitan](https://github.com/lowRISC/opentitan) `hw/ip/aes` | lowRISC contributors | Apache-2.0 |
| `designs/spi_device` | OpenTitan `hw/ip/spi_device` | lowRISC contributors | Apache-2.0 |
| `designs/sysrst_ctrl` | OpenTitan `hw/ip/sysrst_ctrl` | lowRISC contributors | Apache-2.0 |
| `designs/opentitan_i2c` | OpenTitan `hw/ip/i2c` | lowRISC contributors | Apache-2.0 |
| `designs/openmsp430` | [openMSP430](https://opencores.org/projects/openmsp430) | Copyright (C) 2009, Olivier Girard | BSD 3-Clause |
| `designs/sockit` | [sockit_owm](https://opencores.org/projects/sockit_owm), 1-wire master | Copyright (C) 2010, Iztok Jeras | LGPL-3.0-or-later (RTL) |
| `designs/APB` | [apbi2c](https://opencores.org/projects/apbi2c), APB to I2C | Copyright (C) 2009 Authors and OPENCORES.ORG; Felipe Fernandes Da Costa | LGPL-2.1-or-later |
| `designs/uart` | [uart2bus](https://opencores.org/projects/uart2bus), UART to bus | Moti Litochevski | see note below |

## Notes per design

**OpenTitan (`aes`, `spi_device`, `sysrst_ctrl`, `opentitan_i2c`).** Every RTL
file carries the header `Copyright lowRISC contributors (OpenTitan project)`
and `SPDX-License-Identifier: Apache-2.0`. The Markdown files under `spec/` are
the corresponding OpenTitan IP documentation, from the same repository and
under the same license. The full license text is at
<https://www.apache.org/licenses/LICENSE-2.0>.

**openMSP430.** Every RTL file carries the BSD 3-Clause license text in its
header, which is the notice the license requires to be retained.
`spec/openMSP430.pdf` is the project's own documentation.

**SoCKit 1-wire master (`sockit`).** `sockit_owm.v` and
`onewire_slave_model.v` state the GNU Lesser General Public License, version 3
or later, in their headers. `wishbone2bus.v` comes from the same project and
has no header of its own. `spec/sockit.pdf` is the project manual. The LGPL
text is at <https://www.gnu.org/licenses/lgpl-3.0.html>.

**APB to I2C (`APB`).** The three RTL files state the GNU Lesser General Public
License, version 2.1 or later, in their headers. `spec/apbi2c_spec.pdf` is the
project specification. The LGPL text is at
<https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html>.

**UART to bus (`uart`).** The RTL files as distributed by the project carry no
license header, and no license text is reproduced here. Refer to the upstream
project page for the terms under which it is offered before redistributing
these files further. `spec/uart.pdf` is the project's core documentation.

## Assertion and plan files

- `designs/{aes,spi_device,sysrst_ctrl,opentitan_i2c}/sva/*.txt` are assertions
  taken from the OpenTitan RTL itself (the `` `ASSERT `` statements in the
  source), one per line, each annotated with the module it came from. They are
  derived from OpenTitan and are under Apache-2.0.
- `designs/{APB,uart,sockit,openmsp430}/sva/all_svas.txt` and
  `plans/nl_plans.txt` are machine-generated assertions and natural-language
  test plans for those designs. They are the inputs SpecAlign audits and
  refines, and are provided as benchmark data.
