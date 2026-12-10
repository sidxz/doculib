// A past answer as a PDF (doculib.web.report). Its data comes in as JSON in sys.inputs.data;
// every string is shown as text, never read as markup. The colours are the page's light theme.
#let d = json(bytes(sys.inputs.data))
#let ink = rgb("#1c2530")
#let soft = rgb("#46515c")
#let muted = rgb("#56606b")
#let rule = rgb("#d3d9d7")
#let chip-fill = rgb("#e7ecea")
#let marker = rgb("#fbe68a")
#let blue = rgb("#1f5fbf")
#let side-colour = (supports: rgb("#1e6a4e"), refutes: rgb("#9b2c2c"), near_misses: rgb("#7a5a10"))
#let lean-colour = (yes: rgb("#1e6a4e"), no: rgb("#9b2c2c"), unsure: rgb("#7a5a10"))

// DocuStore's "cited compound" mark, as the page's header draws it, its ink the page's
#let mark = image(bytes("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>
  <defs><linearGradient id='hue' gradientUnits='userSpaceOnUse' x1='20' y1='16' x2='28' y2='7'>
  <stop offset='0' stop-color='#37d7fa'/><stop offset='0.4' stop-color='#4b72fe'/>
  <stop offset='0.68' stop-color='#ff8df2'/><stop offset='1' stop-color='#ff8705'/>
  </linearGradient></defs>
  <path d='M19 12.9 V6 H5 V26 H19 V15.9' fill='none' stroke='#1c2530' stroke-width='2'/>
  <rect x='8' y='10' width='8' height='2' fill='#1c2530'/>
  <rect x='8' y='14' width='5' height='2' fill='#1c2530' opacity='.33'/>
  <circle cx='10.5' cy='19.3' r='1.8' fill='#1c2530'/>
  <line x1='12.4' y1='18.2' x2='20.45' y2='13.55' stroke='#1c2530' stroke-width='1.8'/>
  <polygon points='24,7.1 27.81,9.3 27.81,13.7 24,15.9 20.19,13.7 20.19,9.3' fill='none'
    stroke='url(#hue)' stroke-width='2'/></svg>"), format: "svg", height: 22pt)
#let logo = box(grid(
  columns: 2,
  column-gutter: 3pt,
  align: horizon,
  mark,
  stack(
    spacing: 2pt,
    text(9pt, weight: "bold", tracking: 0.12em, fill: ink)[DOCULIB],
    text(6.5pt, style: "italic", tracking: 0.08em, fill: muted)[M. TUBERCULOSIS],
  ),
))

#set document(title: d.title)
#set page(
  paper: "us-letter",
  margin: (x: 2cm, top: 2.4cm, bottom: 2.2cm),
  header: grid(
    columns: (1fr, auto),
    align: (left + horizon, right + horizon),
    text(8.5pt, fill: muted)[DocuLib Export by #d.by · #d.exported],
    logo,
  ),
  footer: context align(right, text(8pt, fill: muted, counter(page).display("1 / 1", both: true))),
)
#set text(font: "Libertinus Serif", size: 10.5pt, fill: ink)
#set par(leading: 0.62em, spacing: 0.9em)
#show heading: set text(fill: ink)
#show heading.where(level: 1): it => block(above: 1.4em, below: 0.6em, text(13pt, it.body))
#show link: set text(fill: blue)

#let small(body, fill: muted) = text(8.5pt, fill: fill, body)
#let chip(body, dashed: false) = box(
  fill: if dashed { none } else { chip-fill },
  stroke: if dashed { (paint: ink, thickness: 0.5pt, dash: "dashed") } else { none },
  inset: (x: 4pt, y: 2pt),
  outset: (y: 1pt),
  radius: 2pt,
  text(8.5pt, body),
)
#let swatch(fill) = box(width: 7pt, height: 7pt, radius: 1pt, fill: fill, baseline: 1pt)

= Claim
#text(13pt, d.claim)

= Read as
#d.read_as

= Decomposition
#d.chips.map(c => chip(dashed: c.k == "excludes")[
  #text(fill: muted, c.k) #c.v#if c.at("also", default: none) != none [ #text(fill: muted)[also #c.also]]
]).join(h(4pt))

#if d.summary != none [
  = Summary
  #if d.summary.label != none {
    block(below: 0.7em, text(12pt, weight: "bold", fill: lean-colour.at(d.summary.lean), d.summary.label))
  }
  #for p in d.summary.paragraphs { par(p) }
]

#if d.years != none {
  let y = d.years
  heading[Evidence by year]
  grid(
    columns: (auto,) + (1fr,) * y.labels.len(),
    column-gutter: 1.5pt,
    row-gutter: 2pt,
    [],
    ..y.labels.map(l => if l == none { [] } else { align(center, text(6.5pt, fill: muted, l)) }),
    ..y.rows.map(r => (
      pad(right: 5pt, small(r.name, fill: soft)),
      ..r.cells.map(c => box(
        width: 100%,
        height: 10pt,
        radius: 1pt,
        fill: if c == none { chip-fill } else { side-colour.at(r.side).lighten(c * 1%) },
      )),
    )).flatten(),
  )
  v(2pt)
  small[
    Papers that year: #swatch(chip-fill) none
    #for l in y.legend [#swatch(ink.lighten(l.shade * 1%)) #l.n ]
    #if y.undated > 0 [· #y.undated undated #if y.undated == 1 [paper] else [papers] not shown]
  ]
}

#let item(it) = block(above: 0.9em)[
  #let tags = it.badges.map(b => chip(b))
  #if it.n != none or tags.len() > 0 {
    block(below: 0.5em, ((if it.n != none { text(9pt, weight: "bold", fill: blue)[[#it.n]] },) + tags)
      .filter(x => x != none).join(h(4pt)))
  }
  #it.passage.map(r => if r.mark { highlight(fill: marker, r.t) } else { text(fill: soft, r.t) }).join[ ]
  #if it.reason != none { block(above: 0.6em, small(fill: soft)[Near miss: #it.reason]) }
  #if it.note != none {
    block(above: 0.6em, small(fill: soft)[DocuLib Reviewer's Note: #text(fill: ink, weight: "bold", it.note)])
  }
  #if it.section != none { block(above: 0.4em, small[Section: #it.section]) }
]

#for s in d.sides [
  = #s.name (#s.count)
  #if s.papers.len() == 0 { small[None.] }
  #for p in s.papers {
    block(
      width: 100%,
      above: 1.1em,
      inset: (left: 9pt, y: 1pt),
      stroke: (left: 2pt + side-colour.at(s.side)),
    )[
      #if p.retracted { text(9pt, weight: "bold", fill: rgb("#a3141f"))[RETRACTED] + h(4pt) }
      #text(weight: "bold", p.title)
      #if p.cite != none { linebreak() + small(fill: soft, p.cite) }
      #linebreak()
      #small({
        let parts = (if p.url != none { link(p.url, p.id) } else { p.id },)
        if p.doi != none { parts.push(link(p.doi_url, "doi:" + p.doi)) }
        if p.citations != none { parts.push(p.citations) }
        parts += p.badges.map(b => chip(b))
        parts.join(h(8pt))
      })
      #for it in p.items { item(it) }
    ]
  }
]

#block(breakable: false, above: 2em)[
  #line(length: 100%, stroke: 0.5pt + rule)
  = Run details
  #grid(
    columns: (auto, 1fr),
    column-gutter: 14pt,
    row-gutter: 6pt,
    small[Run], text(9pt, d.run.id),
    small[Asked], text(9pt, d.run.asked),
    ..d.run.models.map(m => (small(m.step), text(9pt, m.model))).flatten(),
  )
]
