/* Runs once after the timeline figures are rendered (see
   templates/timeline_sections.html.j2) for every plotly figure whose
   layout.meta has `fit_legend` (see build_overview_figure and build_figure in
   figures/timeline.py). The horizontal legend sits above the plot and wraps
   into more rows as the page gets narrower, growing upward into the title.
   After every redraw, including the ones on window resizes, this moves the top
   of the plot down (or back up, but not above `min_top_px`) by making the top
   margin and the figure taller by the same amount, so the plot keeps its
   height, and keeps the title `title_top_px` below the top. */
(function() {
  document.querySelectorAll('.js-plotly-plot').forEach(function(gd) {
    var fit = gd.layout && gd.layout.meta && gd.layout.meta.fit_legend;
    if (!fit) {
      return;
    }
    function fitLegend() {
      var title = gd.querySelector('.gtitle');
      var legend = gd.querySelector('.legend');
      if (!title || !legend) {
        return;
      }
      var shift = Math.ceil(
          title.getBoundingClientRect().bottom + fit.title_gap_px -
          legend.getBoundingClientRect().top);
      var top = gd.layout.margin.t;
      var newTop = Math.max(fit.min_top_px, top + shift);
      // Ignore a 1px shrink, which could flip back and forth with rounding.
      if (newTop === top || shift === -1) {
        return;
      }
      var height = gd.layout.height + newTop - top;
      // to_html gives the div the initial height; it must grow with the figure,
      // or the figure would spill over what comes after it on the page.
      gd.style.height = height + 'px';
      Plotly.relayout(gd, {
        'margin.t': newTop,
        'height': height,
        'title.y': 1 - fit.title_top_px / height,
      });
    }
    gd.on('plotly_afterplot', fitLegend);
    fitLegend();
  });
})();
