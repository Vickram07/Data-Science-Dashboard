"""Automated Report Generation - PDF, PowerPoint, and HTML reports."""

import io
import base64
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
import plotly.graph_objects as go

try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
    from reportlab.lib import colors
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.enum.text import PP_ALIGN
    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False


class ReportGenerator:
    """Generate comprehensive reports in multiple formats."""
    
    def __init__(self):
        self.title = "Data Science Report"
        self.author = "Data Science Dashboard"
        self.date = datetime.now().strftime("%Y-%m-%d")
    
    def generate_pdf_report(
        self,
        data_summary: Dict,
        charts: List[go.Figure],
        ml_results: Optional[Dict] = None,
        insights: Optional[List[str]] = None,
        output_file: str = "report.pdf"
    ) -> bytes:
        """
        Generate PDF report.
        
        Args:
            data_summary: Dictionary with data statistics
            charts: List of Plotly figures
            ml_results: Optional ML results
            insights: Optional list of insights
            output_file: Output filename
            
        Returns:
            PDF bytes
        """
        if not REPORTLAB_AVAILABLE:
            raise ImportError("reportlab not installed. Install with: pip install reportlab")
        
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        story = []
        styles = getSampleStyleSheet()
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#2E86AB'),
            spaceAfter=30
        )
        story.append(Paragraph(self.title, title_style))
        story.append(Paragraph(f"Generated on {self.date}", styles['Normal']))
        story.append(Spacer(1, 0.3*inch))
        
        # Executive Summary
        story.append(Paragraph("Executive Summary", styles['Heading2']))
        summary_text = self._generate_executive_summary(data_summary, ml_results, insights)
        story.append(Paragraph(summary_text, styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
        
        # Data Overview
        story.append(Paragraph("Data Overview", styles['Heading2']))
        if data_summary:
            data_table = [
                ['Metric', 'Value'],
                ['Total Rows', str(data_summary.get('n_rows', 'N/A'))],
                ['Total Columns', str(data_summary.get('n_columns', 'N/A'))],
                ['Missing Values', str(data_summary.get('missing_values', 'N/A'))],
                ['Numeric Columns', str(data_summary.get('n_numeric', 'N/A'))],
                ['Categorical Columns', str(data_summary.get('n_categorical', 'N/A'))]
            ]
            
            t = Table(data_table, colWidths=[3*inch, 3*inch])
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(t)
            story.append(Spacer(1, 0.2*inch))
        
        # ML Results
        if ml_results:
            story.append(PageBreak())
            story.append(Paragraph("Machine Learning Results", styles['Heading2']))
            
            if 'best_model' in ml_results:
                best = ml_results['best_model']
                story.append(Paragraph(f"<b>Best Model:</b> {best.get('name', 'N/A')}", styles['Normal']))
                
                if 'metrics' in best:
                    metrics_text = "<br/>".join([f"<b>{k.upper()}:</b> {v:.4f}" for k, v in best['metrics'].items()])
                    story.append(Paragraph(metrics_text, styles['Normal']))
            
            story.append(Spacer(1, 0.2*inch))
        
        # Insights
        if insights:
            story.append(PageBreak())
            story.append(Paragraph("Key Insights", styles['Heading2']))
            for i, insight in enumerate(insights, 1):
                story.append(Paragraph(f"{i}. {insight}", styles['Normal']))
                story.append(Spacer(1, 0.1*inch))
        
        # Build PDF
        doc.build(story)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        
        return pdf_bytes
    
    def generate_pptx_report(
        self,
        data_summary: Dict,
        charts: List[go.Figure],
        ml_results: Optional[Dict] = None,
        output_file: str = "report.pptx"
    ) -> bytes:
        """
        Generate PowerPoint presentation.
        
        Args:
            data_summary: Dictionary with data statistics
            charts: List of Plotly figures
            ml_results: Optional ML results
            output_file: Output filename
            
        Returns:
            PPTX bytes
        """
        if not PPTX_AVAILABLE:
            raise ImportError("python-pptx not installed. Install with: pip install python-pptx")
        
        prs = Presentation()
        prs.slide_width = Inches(10)
        prs.slide_height = Inches(7.5)
        
        # Title Slide
        title_slide_layout = prs.slide_layouts[0]
        slide = prs.slides.add_slide(title_slide_layout)
        title = slide.shapes.title
        subtitle = slide.placeholders[1]
        
        title.text = self.title
        subtitle.text = f"Generated on {self.date}\n{self.author}"
        
        # Data Overview Slide
        bullet_slide_layout = prs.slide_layouts[1]
        slide = prs.slides.add_slide(bullet_slide_layout)
        shapes = slide.shapes
        
        title_shape = shapes.title
        body_shape = shapes.placeholders[1]
        
        title_shape.text = "Data Overview"
        
        tf = body_shape.text_frame
        tf.text = f"Total Rows: {data_summary.get('n_rows', 'N/A')}"
        
        p = tf.add_paragraph()
        p.text = f"Total Columns: {data_summary.get('n_columns', 'N/A')}"
        p.level = 0
        
        p = tf.add_paragraph()
        p.text = f"Missing Values: {data_summary.get('missing_values', 'N/A')}"
        p.level = 0
        
        # ML Results Slide
        if ml_results and 'best_model' in ml_results:
            slide = prs.slides.add_slide(bullet_slide_layout)
            shapes = slide.shapes
            
            title_shape = shapes.title
            body_shape = shapes.placeholders[1]
            
            title_shape.text = "Machine Learning Results"
            
            best = ml_results['best_model']
            tf = body_shape.text_frame
            tf.text = f"Best Model: {best.get('name', 'N/A')}"
            
            if 'metrics' in best:
                for metric, value in best['metrics'].items():
                    p = tf.add_paragraph()
                    p.text = f"{metric.upper()}: {value:.4f}"
                    p.level = 1
        
        # Save to bytes
        buffer = io.BytesIO()
        prs.save(buffer)
        pptx_bytes = buffer.getvalue()
        buffer.close()
        
        return pptx_bytes
    
    def generate_html_report(
        self,
        data_summary: Dict,
        charts: List[go.Figure],
        ml_results: Optional[Dict] = None,
        insights: Optional[List[str]] = None
    ) -> str:
        """
        Generate interactive HTML report.
        
        Args:
            data_summary: Dictionary with data statistics
            charts: List of Plotly figures
            ml_results: Optional ML results
            insights: Optional list of insights
            
        Returns:
            HTML string
        """
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{self.title}</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .section {{
            background: white;
            padding: 25px;
            margin-bottom: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{ margin: 0; font-size: 2.5em; }}
        h2 {{ color: #667eea; border-bottom: 2px solid #667eea; padding-bottom: 10px; }}
        .metric {{ display: inline-block; margin: 10px 20px 10px 0; }}
        .metric-label {{ font-weight: bold; color: #666; }}
        .metric-value {{ font-size: 1.2em; color: #333; }}
        .insight {{ padding: 15px; margin: 10px 0; background: #f0f7ff; border-left: 4px solid #667eea; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #667eea; color: white; }}
        tr:hover {{ background-color: #f5f5f5; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{self.title}</h1>
        <p>Generated on {self.date} | {self.author}</p>
    </div>
    
    <div class="section">
        <h2>Executive Summary</h2>
        <p>{self._generate_executive_summary(data_summary, ml_results, insights)}</p>
    </div>
    
    <div class="section">
        <h2>Data Overview</h2>
        <div class="metric">
            <span class="metric-label">Total Rows:</span>
            <span class="metric-value">{data_summary.get('n_rows', 'N/A')}</span>
        </div>
        <div class="metric">
            <span class="metric-label">Total Columns:</span>
            <span class="metric-value">{data_summary.get('n_columns', 'N/A')}</span>
        </div>
        <div class="metric">
            <span class="metric-label">Missing Values:</span>
            <span class="metric-value">{data_summary.get('missing_values', 'N/A')}</span>
        </div>
    </div>
"""
        
        # Add ML Results
        if ml_results and 'best_model' in ml_results:
            best = ml_results['best_model']
            html += """
    <div class="section">
        <h2>Machine Learning Results</h2>
        <p><strong>Best Model:</strong> """ + best.get('name', 'N/A') + """</p>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
"""
            if 'metrics' in best:
                for metric, value in best['metrics'].items():
                    html += f"            <tr><td>{metric.upper()}</td><td>{value:.4f}</td></tr>\n"
            
            html += """        </table>
    </div>
"""
        
        # Add Insights
        if insights:
            html += """
    <div class="section">
        <h2>Key Insights</h2>
"""
            for insight in insights:
                html += f'        <div class="insight">{insight}</div>\n'
            
            html += """    </div>
"""
        
        # Add Charts
        if charts:
            html += """
    <div class="section">
        <h2>Visualizations</h2>
"""
            for i, chart in enumerate(charts):
                chart_html = chart.to_html(include_plotlyjs=False, div_id=f"chart_{i}")
                html += f"        {chart_html}\n"
            
            html += """    </div>
"""
        
        html += """
</body>
</html>
"""
        return html
    
    def _generate_executive_summary(
        self,
        data_summary: Dict,
        ml_results: Optional[Dict],
        insights: Optional[List[str]]
    ) -> str:
        """Generate executive summary text."""
        summary = f"This report analyzes a dataset with {data_summary.get('n_rows', 'N/A')} rows and {data_summary.get('n_columns', 'N/A')} columns. "
        
        if ml_results and 'best_model' in ml_results:
            best = ml_results['best_model']
            summary += f"The best performing model is {best.get('name', 'N/A')}. "
        
        if insights:
            summary += f"Key insights include: {insights[0] if insights else 'N/A'}"
        
        return summary
