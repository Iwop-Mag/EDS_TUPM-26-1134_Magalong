from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import InputRequired, Email, Length, EqualTo


class RegisterForm(FlaskForm):
    email = StringField(
        'Email Address',
        validators=[InputRequired(), Email(), Length(max=150)]
    )
    password = PasswordField(
        'Password',
        validators=[InputRequired(), Length(min=6, max=128)]
    )
    confirm_password = PasswordField(
        'Confirm Password',
        validators=[
            InputRequired(),
            EqualTo('password', message='Passwords must match.')
        ]
    )
    submit = SubmitField('Create Account')


class LoginForm(FlaskForm):
    email = StringField(
        'Email Address',
        validators=[InputRequired(), Email()]
    )
    password = PasswordField(
        'Password',
        validators=[InputRequired()]
    )
    submit = SubmitField('Sign In')


class ActionForm(FlaskForm):
    """Empty CSRF-protected form for state-changing POST actions (Run Analysis, Sign Out)."""
    submit = SubmitField('Submit')