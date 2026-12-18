local result_cell

-- Standalone notebooks need published URLs. Keep readers of the rendered
-- site in their current version, including an unpublished local preview.
function Link(link)
  if not quarto.doc.input_file:match("%.ipynb$") then return end
  local id = link.target:match("^#scrollTo=(.+)$")
  if id then
    result_cell = id
    link.target = "#example-results"
    return link
  end
  local page = link.target:match("^https://githubpsyche%.github%.io/jaxcmr/(.*)$")
  if not page then return end
  if page:sub(-1) == "/" then page = page .. "index.html" end
  if page:match("^templates/data/") then
    link.target = pandoc.path.join({quarto.project.offset, page})
    link.attributes.download = ""
    return link
  end
  if page:match("%.html$") or page:match("%.html#") then
    link.target = pandoc.path.join({quarto.project.offset, page})
    return link
  end
end

-- A Colab jump targets the result cell. In HTML skip directly to its first output.
function Div(cell)
  if not result_cell or cell.identifier ~= result_cell then return end
  for _, block in ipairs(cell.content) do
    if block.t == "Div" and block.classes:includes("cell-output") then
      block.identifier = "example-results"
      return cell
    end
  end
end
